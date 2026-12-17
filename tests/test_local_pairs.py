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
        for ids, left, right, valid in model.projected_blocks(self.batch):
            block = model.local_logits(left, right)
            for j, i in enumerate(ids):
                seen.append(i)
                a, b, _ = self.rows[i]
                self.assertEqual(valid[j].sum().item(), 16 * len(a.features) * len(b.features))
                torch.testing.assert_close(block[j, valid[j]], logits[i])
        self.assertCountEqual(seen, range(len(self.rows)))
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
        direct = sum(model.block_loss(a, b, mask, self.labels[ids])
                     for ids, a, b, mask in model.projected_blocks(self.batch)) / len(self.rows)
        gradients = torch.autograd.grad(direct, tuple(model.parameters()))
        torch.manual_seed(123)
        loss = model.local_loss(self.batch, self.labels)
        loss.backward()
        torch.testing.assert_close(loss, direct)
        for parameter, expected in zip(model.parameters(), gradients, strict=True):
            torch.testing.assert_close(parameter.grad, expected)

    def test_prior_and_short_topk(self):
        prior = training_log_prior([0, 1, 0, 0], 2)
        torch.testing.assert_close(prior.exp(), torch.tensor([0.75, 0.25]))
        with self.assertRaises(ValueError):
            training_log_prior([0, 0], 2)
        logits = torch.stack((prior, prior, torch.tensor([1000., -1000.]))).unsqueeze(0)
        scores = pool_scores(logits, torch.tensor([[True, True, False]]), prior)
        torch.testing.assert_close(scores["A"][0], prior)
        for rule in "BCD":
            torch.testing.assert_close(scores[rule], torch.zeros(1, 2))
