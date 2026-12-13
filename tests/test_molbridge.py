"""覆盖联合图的构造、填充和单样本训练。可用 unittest discover -s tests 运行。"""

import unittest
from copy import deepcopy

import torch

from method.data import DrugPairBatch, collate_pairs, molecule_graph
from method.model import MolBridge, assemble_pair
from method.train import batch_loss, evaluate


class MolBridgeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.model_args = dict(num_classes=3, hidden_dim=8, ffn_dim=16, num_heads=2,
                               num_layers=2, dropout=0.0, classifier_dim=8)
        self.model = MolBridge(**self.model_args)
        self.pair = (molecule_graph("CO"), molecule_graph("N"), 2)

    def test_chemical_bonds_and_full_molecule(self):
        """一个含 60 个原子的分子应完整保留，药物之间的化学键块应为零。"""
        long_pair = (molecule_graph("C" * 60), molecule_graph("O"), 0)
        pairs, labels = collate_pairs([self.pair, long_pair])
        features, bonds, padding, flat_atom = assemble_pair(pairs)

        self.assertEqual(features.shape, (2, 61, 75))
        self.assertEqual((~padding).sum(1).tolist(), [3, 61])
        self.assertEqual(labels.tolist(), [2, 0])
        torch.testing.assert_close(flat_atom, (~padding).flatten().nonzero(as_tuple=True)[0])
        torch.testing.assert_close(bonds[0, :3, :3], torch.tensor(
            [[1., 1., 0.], [1., 1., 0.], [0., 0., 1.]]
        ))
        torch.testing.assert_close(bonds.diagonal(dim1=1, dim2=2), (~padding).float())
        self.assertEqual(bonds[1, :60, 60].count_nonzero().item(), 0)
        self.assertEqual(bonds[1, 60, :60].count_nonzero().item(), 0)

    def test_drug_columns_and_pair_alignment(self):
        """左右最长分子来自不同行时，仍须按行配对并紧凑排列。"""
        small, large = molecule_graph("N"), molecule_graph("CCCO")
        pairs, labels = collate_pairs([(small, large, 1), (large, small, 2)])
        self.assertEqual(pairs.pair_ptr.tolist(), [0, 5, 10])
        self.assertEqual(pairs.split.tolist(), [1, 9])
        self.assertEqual(labels.tolist(), [1, 2])
        features, bonds, padding, _ = assemble_pair(pairs)
        self.assertEqual(features.shape, (2, 5, 75))
        self.assertFalse(padding.any())
        for i, (left, right) in enumerate([(small, large), (large, small)]):
            torch.testing.assert_close(features[i], torch.cat([left.features, right.features]))
            torch.testing.assert_close(bonds[i], torch.block_diag(left.bonds, right.bonds))

    def test_batched_assembly_matches_individual_pairs(self):
        """单药对与混合长短的批次都应保留原子顺序、键权重和全部补位。"""
        short = molecule_graph("N")
        long = molecule_graph("CCCCO")
        weighted = long._replace(bonds=long.bonds * torch.arange(1, 6)[:, None])
        batches = [[(weighted, short, 0)],
                   [(short, weighted, 0), (long, short, 1), (short, short, 2)]]
        for samples in batches:
            with self.subTest(batch_size=len(samples)):
                pairs, _ = collate_pairs(samples)
                features, bonds, padding, _ = assemble_pair(pairs)
                width = max(len(left.features) + len(right.features) for left, right, _ in samples)
                self.assertEqual(features.shape[:2], (len(samples), width))
                original = [graph for left, right, _ in samples for graph in (left, right)]
                torch.testing.assert_close(pairs.features, torch.cat([graph.features for graph in original]))
                self.assertEqual(pairs.bond_index.size(1), sum(graph.bonds.count_nonzero().item() for graph in original))
                for index, (left, right, _) in enumerate(samples):
                    atoms = torch.cat([left.features, right.features])
                    adjacency = torch.block_diag(left.bonds, right.bonds)
                    missing = width - len(atoms)
                    torch.testing.assert_close(features[index], torch.nn.functional.pad(atoms, (0, 0, 0, missing)),
                                               rtol=0, atol=0)
                    torch.testing.assert_close(bonds[index], torch.nn.functional.pad(adjacency, (0, missing, 0, missing)),
                                               rtol=0, atol=0)
                    torch.testing.assert_close(padding[index], torch.arange(width) >= len(atoms))

    def test_other_pair_padding_does_not_change_prediction(self):
        """同一对药单独评估或和更长的药对一起评估，分数应一致。"""
        self.model.eval()
        alone = collate_pairs([self.pair])
        mixed = collate_pairs([self.pair, (molecule_graph("CCCO"), molecule_graph("CN"), 0)])
        left, right, _ = self.pair
        single = DrugPairBatch.from_pairs([(left, right)])
        with torch.inference_mode():
            scores = self.model(single)
            torch.testing.assert_close(scores, self.model(alone[0]))
            padded_scores = self.model(mixed[0])
            torch.testing.assert_close(scores[0], padded_scores[0], rtol=1e-5, atol=1e-5)
            _, predictions, _ = evaluate(self.model, [alone], "cpu")
        self.assertEqual(predictions, scores.argmax(1).tolist())

    def test_compact_ffn_matches_dense_predictions_and_gradients(self):
        """长度不同的药对只把真实原子送入各层 FFN，输出和梯度对照原始计算。"""
        model = self.model.eval()
        reference = deepcopy(model)
        pairs, labels = collate_pairs([
            self.pair, (molecule_graph("CCCCO"), molecule_graph("CN"), 0),
            (molecule_graph("N"), molecule_graph("CCO"), 1),
        ])
        shapes = []

        def record_shape(_module, inputs):
            shapes.append(tuple(inputs[0].shape))

        for block in model.blocks:
            self.addCleanup(block.ffn.register_forward_pre_hook(record_shape).remove)
        actual = model(pairs)
        self.assertEqual(shapes, [(14, 8)] * len(model.blocks))

        features, bonds, padding, _ = assemble_pair(pairs)
        atoms = reference.atom_encoder(features)
        adjacency = reference.joint_adjacency(atoms, bonds, padding)
        multiscale = atoms
        for block in reference.blocks:
            atoms = block(atoms, adjacency)
            multiscale = multiscale + atoms
        expected = reference.classifier(multiscale.masked_fill(padding.unsqueeze(-1), 0).sum(dim=1))
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        self.assertEqual(actual.argmax(1).tolist(), expected.argmax(1).tolist())

        batch_loss(actual, labels).backward()
        batch_loss(expected, labels).backward()
        for (name, parameter), expected_parameter in zip(model.named_parameters(), reference.parameters()):
            with self.subTest(parameter=name):
                torch.testing.assert_close(parameter.grad, expected_parameter.grad, rtol=1e-5, atol=1e-6)

    def test_concat_matches_independent_molecules_and_gradients(self):
        """对照逐个分子独立传播、分别求和再拼接，覆盖变长、交换顺序与相同分子。"""
        args = dict(self.model_args, num_layers=3, use_learned_graph=False)
        model = MolBridge(**args, pair_readout="concat").eval()
        reference = deepcopy(model)
        left, right = molecule_graph("N"), molecule_graph("CCCCO")
        samples = [(left, right, 0), (right, left, 1), self.pair, (left, left, 2)]
        pairs, labels = collate_pairs(samples)

        def encode(graph):
            atoms = reference.atom_encoder(graph.features)
            states = [atoms]
            for block in reference.blocks:
                atoms = block(atoms, graph.bonds)
                states.append(atoms)
            return torch.stack(states).sum(dim=(0, 1))

        pooled = torch.stack([torch.cat((encode(a), encode(b))) for a, b, _ in samples])
        expected = reference.classifier(pooled)
        inputs = []
        handle = model.classifier.register_forward_pre_hook(
            lambda _, args: inputs.append(args[0].detach())
        )
        self.addCleanup(handle.remove)
        actual = model(pairs)
        torch.testing.assert_close(inputs[0], pooled, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        single, _ = collate_pairs([self.pair])
        torch.testing.assert_close(model(single)[0], actual[2], rtol=1e-5, atol=1e-5)

        batch_loss(actual, labels).backward()
        batch_loss(expected, labels).backward()
        for (name, parameter), other in zip(model.named_parameters(), reference.parameters()):
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                torch.testing.assert_close(parameter.grad, other.grad, rtol=1e-5, atol=1e-6)

    def test_concat_preserves_backbone_and_only_widens_classifier_input(self):
        """相同种子下，/3 和 /4 的编码器与三轮 MGRM 初值完全一致。"""
        args = dict(self.model_args, num_layers=3, use_learned_graph=False)
        torch.manual_seed(42)
        summed = MolBridge(**args, pair_readout="sum")
        torch.manual_seed(42)
        concat = MolBridge(**args, pair_readout="concat")
        for name, weight in summed.state_dict().items():
            if not name.startswith("classifier."):
                torch.testing.assert_close(concat.state_dict()[name], weight, rtol=0, atol=0)
        self.assertEqual(summed.classifier[0].in_features, 8)
        self.assertEqual(concat.classifier[0].in_features, 16)
        with self.assertRaisesRegex(ValueError, "pair_readout"):
            MolBridge(**args, pair_readout="invalid")

    def test_qk_matches_multihead_attention_weights(self):
        """相同 Q/K 参数下，对照 PyTorch 的多头边权，覆盖补位和训练时的 dropout。"""
        reference = torch.nn.MultiheadAttention(8, 2, dropout=0.25, batch_first=True)
        model = self.model
        model.edge_dropout.p = reference.dropout
        with torch.no_grad():
            reference.in_proj_bias.normal_()
            model.edge_qk.weight.copy_(reference.in_proj_weight[:16])
            model.edge_qk.bias.copy_(reference.in_proj_bias[:16])

        atoms = torch.randn(2, 5, 8, requires_grad=True)
        graph_inputs = atoms.detach()
        padding = torch.tensor([[False, False, True, True, True], [False] * 5])
        bonds = torch.diag_embed((~padding).float())
        padded_edges = padding.unsqueeze(1) | padding.unsqueeze(2)
        upstream = torch.randn_like(bonds)
        weights_before_dropout = []
        hook = model.edge_dropout.register_forward_pre_hook(
            lambda _module, inputs: weights_before_dropout.append(inputs[0].detach())
        )
        self.addCleanup(hook.remove)
        for training in (False, True):
            with self.subTest(training=training):
                reference.train(training)
                model.train(training)
                torch.manual_seed(31)
                _, weights = reference(graph_inputs, graph_inputs, graph_inputs, key_padding_mask=padding)
                # 混合系数初始值为 0.5，补位行列都应为零。
                expected = ((bonds + weights) / 2).masked_fill(padded_edges, 0)
                torch.manual_seed(31)
                actual = model.joint_adjacency(atoms, bonds, padding)
                torch.testing.assert_close(actual, expected)
                weights = weights_before_dropout[-1]
                self.assertTrue(torch.isfinite(weights).all())
                self.assertEqual(weights.masked_select(padding[:, None, :, None]).count_nonzero().item(), 0)

                model.zero_grad()
                reference.zero_grad()
                actual.backward(upstream)
                self.assertIsNone(atoms.grad)
                expected.backward(upstream)
                torch.testing.assert_close(model.edge_qk.weight.grad, reference.in_proj_weight.grad[:16])
                torch.testing.assert_close(model.edge_qk.bias.grad, reference.in_proj_bias.grad[:16])

    def test_single_pair_training(self):
        """最后一个药对也参与训练，梯度能回到建图和原子编码。"""
        self.model.train()
        self.assertIsInstance(self.model.classifier[2], torch.nn.LayerNorm)
        pairs, labels = collate_pairs([self.pair])
        scores = self.model(pairs)
        self.assertEqual(scores.shape, (1, 3))
        batch_loss(scores, labels).backward()
        for weight in (
            self.model.atom_encoder[0].weight,
            self.model.graph_mix_logit,
            self.model.classifier[2].weight,
        ):
            self.assertIsNotNone(weight.grad)
            self.assertTrue(torch.isfinite(weight.grad).all())
            self.assertGreater(weight.grad.abs().sum().item(), 0)

    def test_bond_only_uses_original_adjacency_in_each_layer(self):
        """长短混批时，每层直接用带自环的化学键图，且共享模块照常反传。"""
        model = MolBridge(**self.model_args, use_learned_graph=False)
        samples = [self.pair, (molecule_graph("CCCO"), molecule_graph("CN"), 0)]
        pairs, labels = collate_pairs(samples)
        expected = torch.zeros((len(samples), pairs.max_atoms, pairs.max_atoms))
        for index, (left, right, _) in enumerate(samples):
            # 块对角图保留各分子的自环，跨分子位置与补位保持为零。
            adjacency = torch.block_diag(left.bonds, right.bonds)
            width = adjacency.size(0)
            expected[index, :width, :width] = adjacency

        adjacencies = []

        def record_adjacency(_block, inputs):
            adjacencies.append(inputs[1].detach().clone())

        for block in model.blocks:
            self.addCleanup(block.register_forward_pre_hook(record_adjacency).remove)

        loss = batch_loss(model(pairs), labels)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertEqual(len(adjacencies), len(model.blocks))
        for adjacency in adjacencies:
            torch.testing.assert_close(adjacency, expected, rtol=0, atol=0)
        for weight in (model.atom_encoder[0].weight, model.blocks[0].ffn[0].weight,
                       model.classifier[-1].weight):
            self.assertTrue(torch.isfinite(weight.grad).all())
            self.assertGreater(weight.grad.abs().sum().item(), 0)

    def test_bond_only_shares_initial_weights_with_c24(self):
        torch.manual_seed(19)
        model = MolBridge(**self.model_args, use_learned_graph=False)
        full_weights, bond_only_weights = self.model.state_dict(), model.state_dict()
        self.assertEqual(full_weights.keys() - bond_only_weights.keys(),
                         {"edge_qk.weight", "edge_qk.bias", "graph_mix_logit"})
        for name, weight in bond_only_weights.items():
            torch.testing.assert_close(weight, full_weights[name], rtol=0, atol=0)
