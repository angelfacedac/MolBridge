"""覆盖联合图的构造、填充和单样本训练。可用 unittest discover -s tests 运行。"""

import unittest
from copy import deepcopy

import torch

from method.data import DrugPairBatch, MotifPairBatch, collate_motif_pairs, molecule_graph, molecule_motifs
from method.model import MolBridge, assemble_pair
from method.train import batch_loss, evaluate


class MolBridgeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.model = MolBridge(num_classes=3, hidden_dim=8, ffn_dim=16, num_layers=2, dropout=0.0, classifier_dim=8)
        self.pair = (molecule_motifs("CO"), molecule_motifs("N"), 2)

    def test_chemical_bonds_and_full_molecule(self):
        """一个含 60 个原子的分子应完整保留，药物之间的化学键块应为零。"""
        long_pair = (molecule_motifs("C" * 60), molecule_motifs("O"), 0)
        pairs, labels = collate_motif_pairs([self.pair, long_pair])
        features, bonds, padding, flat_atom = assemble_pair(pairs.atoms)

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
        small, large = molecule_motifs("N"), molecule_motifs("CCCO")
        pairs, labels = collate_motif_pairs([(small, large, 1), (large, small, 2)])
        self.assertEqual(pairs.atoms.pair_ptr.tolist(), [0, 5, 10])
        self.assertEqual(pairs.atoms.split, (1, 9))
        self.assertEqual(labels.tolist(), [1, 2])
        features, bonds, padding, _ = assemble_pair(pairs.atoms)
        self.assertEqual(features.shape, (2, 5, 75))
        self.assertFalse(padding.any())
        small_graph, large_graph = molecule_graph("N"), molecule_graph("CCCO")
        for i, (left, right) in enumerate([(small_graph, large_graph), (large_graph, small_graph)]):
            torch.testing.assert_close(features[i], torch.cat([left.features, right.features]))
            torch.testing.assert_close(bonds[i], torch.block_diag(left.bonds, right.bonds))

    def test_batched_assembly_matches_individual_pairs(self):
        """单药对与混合长短的批次都应保留原子顺序、键权重和全部补位。"""
        short = molecule_graph("N")
        long = molecule_graph("CCCCO")
        weighted = long._replace(bonds=long.bonds * torch.arange(1, 6)[:, None])
        batches = [[(weighted, short)], [(short, weighted), (long, short), (short, short)]]
        for samples in batches:
            with self.subTest(batch_size=len(samples)):
                pairs = DrugPairBatch.from_pairs(samples)
                features, bonds, padding, _ = assemble_pair(pairs)
                width = max(len(left.features) + len(right.features) for left, right in samples)
                self.assertEqual(features.shape[:2], (len(samples), width))
                original = [graph for pair in samples for graph in pair]
                torch.testing.assert_close(pairs.features, torch.cat([graph.features for graph in original]))
                self.assertEqual(pairs.bond_index.size(1), sum(graph.bonds.count_nonzero().item() for graph in original))
                for index, (left, right) in enumerate(samples):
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
        alone = collate_motif_pairs([self.pair])
        mixed = collate_motif_pairs([self.pair, (molecule_motifs("CCCOCC"), molecule_motifs("CCOCC"), 0)])
        left, right, _ = self.pair
        single = MotifPairBatch.from_pairs([(left, right)])
        with torch.inference_mode():
            scores = self.model(single)
            torch.testing.assert_close(scores, self.model(alone[0]))
            padded_scores = self.model(mixed[0])
            torch.testing.assert_close(scores[0], padded_scores[0], rtol=1e-5, atol=1e-5)
            _, predictions, _ = evaluate(self.model, [alone], "cpu")
        self.assertEqual(predictions, scores.argmax(1).tolist())

    def test_compact_ffn_matches_dense_predictions_and_gradients(self):
        """FFN 只处理真实原子与 motif，结果与含补位的计算一致。"""
        model = self.model.eval()
        reference = deepcopy(model)
        pairs, labels = collate_motif_pairs([
            self.pair, (molecule_motifs("CCCOCC"), molecule_motifs("CCOCC"), 0),
            (molecule_motifs("N"), molecule_motifs("CCO"), 1),
        ])
        shapes = []

        def record_shape(_module, inputs):
            shapes.append(tuple(inputs[0].shape))

        for block in model.blocks:
            self.addCleanup(block.ffn.register_forward_pre_hook(record_shape).remove)
        for block in reference.blocks:
            self.addCleanup(block.register_forward_pre_hook(lambda _block, args: (*args[:2], None)).remove)
        actual = model(pairs)
        real_nodes = len(pairs.atoms.features) + len(pairs.motif_sizes)
        self.assertEqual(shapes, [(real_nodes, 8)] * len(model.blocks))
        expected = reference(pairs)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        self.assertEqual(actual.argmax(1).tolist(), expected.argmax(1).tolist())

        batch_loss(actual, labels).backward()
        batch_loss(expected, labels).backward()
        for (name, parameter), expected_parameter in zip(model.named_parameters(), reference.parameters()):
            with self.subTest(parameter=name):
                torch.testing.assert_close(parameter.grad, expected_parameter.grad, rtol=1e-5, atol=1e-6)

    def test_single_pair_training(self):
        """最后一个药对也参与训练，梯度能回到建图和原子编码。"""
        self.model.train()
        self.assertIsInstance(self.model.classifier[2], torch.nn.LayerNorm)
        pairs, labels = collate_motif_pairs([self.pair])
        scores = self.model(pairs)
        self.assertEqual(scores.shape, (1, 3))
        batch_loss(scores, labels).backward()
        for weight in (
            self.model.atom_encoder[0].weight,
            self.model.expert_routing.router.weight,
            self.model.classifier[2].weight,
        ):
            self.assertIsNotNone(weight.grad)
            self.assertTrue(torch.isfinite(weight.grad).all())
            self.assertGreater(weight.grad.abs().sum().item(), 0)
