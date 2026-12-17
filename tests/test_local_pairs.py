"""用单分子逐个编码、显式拼接的直接写法核对全量局部配对。"""

import unittest

import torch
from torch.nn import functional as F

from method.data import collate_pairs, molecule_graph
from method.local_pairs import LocalPairModel, pool_scores, training_log_prior
from method.model import MolBridge


def encode_one(model, graph):
    atoms = model.atom_encoder(graph.features.double())
    states = [atoms]
    for block in model.blocks:
        atoms = block(atoms, graph.bonds.double())
        states.append(atoms)
    return torch.stack(states, dim=1).flatten(0, 1)


def explicit_logits(model, left, right):
    a, b = encode_one(model, left), encode_one(model, right)
    pairs = torch.cat((a[:, None].expand(-1, len(b), -1), b[None].expand(len(a), -1, -1)), dim=-1)
    return model.classifier(pairs.flatten(0, 1))


class LocalPairTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.args = dict(num_classes=3, hidden_dim=8, ffn_dim=16, classifier_dim=7,
                         num_layers=3, dropout=0.0, use_learned_graph=False, pair_readout="concat")
        rows = [("CCCO", "NCC", 2), ("C", "N", 1), ("N", "CO", 0), ("CO", "N", 1)]
        self.rows = [(molecule_graph(a), molecule_graph(b), y) for a, b, y in rows]
        batch, self.labels = collate_pairs(self.rows)
        self.batch = batch._replace(features=batch.features.double(), bond_weight=batch.bond_weight.double())

    def test_all_scales_order_padding_and_four_rules(self):
        """长短混排，含超出分块目标的单个药对，最后仍按输入顺序返回。"""
        model = LocalPairModel(**self.args, block_size=96).double().eval()
        reference = MolBridge(**self.args).double().eval()
        reference.load_state_dict(model.state_dict())
        prior = torch.tensor([0.2, 0.3, 0.5], dtype=torch.double).log()
        logits = [explicit_logits(reference, a, b) for a, b, _ in self.rows]
        actual = model(self.batch, prior)
        seen = []
        for group, left, right, index in model.projected_blocks(self.batch):
            block = model.local_logits(left, right, index)
            self.assertEqual(len(block), sum(index.counts))
            for i, z in enumerate(block.split(index.counts), start=group.start):
                seen.append(i)
                a, b, _ = self.rows[i]
                n, m = len(a.features), len(b.features)
                self.assertEqual(len(z), 16 * n * m)
                torch.testing.assert_close(z, logits[i])
        self.assertEqual(seen, list(range(len(self.rows))))
        for i, scores in enumerate(logits):
            corrected = scores.softmax(-1).log() - prior
            expected = {"A": scores.mean(0), "B": corrected.mean(0), "C": corrected.amax(0),
                        "D": corrected.sort(dim=0, descending=True).values[:10].mean(0)}
            for rule, target in expected.items():
                torch.testing.assert_close(actual[rule][i], target)

    def test_equal_pair_weight_and_all_gradients(self):
        model = LocalPairModel(**self.args, block_size=96).double()
        reference = MolBridge(**self.args).double()
        reference.load_state_dict(model.state_dict())
        losses = []
        for a, b, label in self.rows:
            logits = explicit_logits(reference, a, b)
            losses.append(F.cross_entropy(logits, torch.full((len(logits),), label)))
        expected = torch.stack(losses).mean()
        actual = model.local_loss(self.batch, self.labels)
        torch.testing.assert_close(actual, expected)
        expected.backward()
        actual.backward()
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, name)
            torch.testing.assert_close(param.grad, reference.get_parameter(name).grad, msg=name)

    def test_recomputation_preserves_dropout(self):
        self.args["dropout"] = 0.3
        model = LocalPairModel(**self.args, block_size=96).double()
        torch.manual_seed(123)
        direct = sum(model.block_loss(a, b, index, self.labels[group])
                     for group, a, b, index in model.projected_blocks(self.batch)) / len(self.rows)
        gradients = torch.autograd.grad(direct, tuple(model.parameters()))
        torch.manual_seed(123)
        loss = model.local_loss(self.batch, self.labels)
        loss.backward()
        torch.testing.assert_close(loss, direct)
        for parameter, expected in zip(model.parameters(), gradients, strict=True):
            torch.testing.assert_close(parameter.grad, expected)

    def test_streamed_backward_matches_checkpoint_with_dropout(self):
        """对齐随机状态，连续三步比较所有梯度、裁剪后的 AdamW 更新与 Dropout。"""
        self.args["dropout"] = 0.3
        old = LocalPairModel(**self.args, block_size=96)
        new = LocalPairModel(**self.args, block_size=96)
        new.load_state_dict(old.state_dict())
        batch, labels = collate_pairs(self.rows)
        optimizers = [torch.optim.AdamW(m.parameters(), lr=0.001) for m in (old, new)]
        for step in range(3):
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            torch.manual_seed(42 + step)
            expected = old.local_loss(batch, labels)
            expected.backward()
            rng = torch.get_rng_state()
            torch.manual_seed(42 + step)
            actual = new.backward_local_loss(batch, labels)
            self.assertFalse(actual.requires_grad)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            for name, param in new.named_parameters():
                self.assertIsNotNone(param.grad)
                torch.testing.assert_close(param.grad, old.get_parameter(name).grad, rtol=0, atol=0, msg=name)
            for model, opt in zip((old, new), optimizers, strict=True):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            torch.testing.assert_close(new.state_dict(), old.state_dict(), rtol=0, atol=0)

    def test_streamed_backward_runs_head_once_per_block(self):
        model = LocalPairModel(**self.args, block_size=96).double()
        blocks = sum(1 for _ in model.projected_blocks(self.batch))
        calls = []
        hook = model.classifier[-1].register_forward_pre_hook(lambda *_: calls.append(1))
        self.addCleanup(hook.remove)
        model.backward_local_loss(self.batch, self.labels)
        self.assertGreater(blocks, 1)
        self.assertEqual(len(calls), blocks)

    def test_training_projects_and_classifies_only_real_pairs(self):
        """两个非等长药对同块时也不能补位。检查投影、Dropout、输出层的行数。"""
        self.args["dropout"] = 0.1
        model = LocalPairModel(**self.args, block_size=224).double()
        counts = []
        for layer in (model.classifier[3], model.classifier[4]):
            seen = []
            counts.append(seen)
            handle = layer.register_forward_pre_hook(lambda _, inputs, seen=seen: seen.append(len(inputs[0])))
            self.addCleanup(handle.remove)
        shapes = [(a.size(0), b.size(0)) for _, a, b, _ in model.projected_blocks(self.batch)]
        self.assertEqual(shapes, [(5, 4), (3, 3)])
        model.backward_local_loss(self.batch, self.labels)
        self.assertEqual(counts, [[208, 64], [208, 64]])

    def test_eval_only_classifies_real_pairs_and_requested_rules(self):
        model = LocalPairModel(**self.args, block_size=96).double().eval()
        counts = []
        hook = model.classifier[-1].register_forward_pre_hook(
            lambda layer, inputs: counts.append(inputs[0].numel() // layer.in_features)
        )
        prior = torch.tensor([0.2, 0.3, 0.5], dtype=torch.double).log()
        full = model(self.batch, prior)
        hook.remove()
        self.assertEqual(sum(counts), sum(16 * len(a.features) * len(b.features) for a, b, _ in self.rows))
        for rule in "ABCD":
            one = model(self.batch, prior, rules=[rule])
            self.assertEqual(list(one), [rule])
            torch.testing.assert_close(one[rule], full[rule], rtol=0, atol=0)

    def test_prior_and_short_topk(self):
        prior = training_log_prior([0, 1, 0, 0], 2)
        torch.testing.assert_close(prior.exp(), torch.tensor([0.75, 0.25]))
        with self.assertRaises(ValueError):
            training_log_prior([0, 0], 2)
        logits = torch.stack((prior, prior))
        scores = pool_scores(logits, [2], prior)
        torch.testing.assert_close(scores["A"][0], prior)
        for rule in "BCD":
            torch.testing.assert_close(scores[rule], torch.zeros(1, 2))
