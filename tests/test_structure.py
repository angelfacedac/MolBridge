"""核对逐跳标签、共享预测头和辅助监督的梯度路径。"""

import unittest
from unittest.mock import patch

import torch

from method.data import molecule_graph
from method.data.dataset import collate_with_structure
from method.data.features import ELEMENTS
from method.model import MolBridge, StructureHead, assemble_drugs
from method.train import structure_loss


class StructureTests(unittest.TestCase):
    def setUp(self):
        self.args = dict(num_classes=3, hidden_dim=8, ffn_dim=16, num_heads=2, num_layers=3,
                         classifier_dim=8, dropout=0.1, cross_attention_readout="residual")

    def test_shortest_distance_counts_each_atom_once(self):
        # 四元环的对角原子有两条等长路径，游离的 F 与环不连通。
        graph = molecule_graph("C1CCC1.F")
        carbon = ELEMENTS.index("C")
        expected = torch.zeros(5, 3, 44)
        expected[graph.features[:, carbon].bool(), :, carbon] = torch.tensor([2., 1., 0.])
        torch.testing.assert_close(graph.hop_counts, expected)

        # 从 N 出发，1、2、3 跳分别只有 C、C、O。按元素识别重编号后的 N。
        chain = molecule_graph("NCCO")
        nitrogen = chain.features[:, ELEMENTS.index("N")].bool()
        expected = torch.zeros(3, 44)
        expected[:2, carbon] = 1
        expected[2, ELEMENTS.index("O")] = 1
        torch.testing.assert_close(chain.hop_counts[nitrogen][0], expected)

    def test_mixed_batch_matches_individual_molecules_and_hops(self):
        samples = [(molecule_graph("O"), molecule_graph("CCN"), 0),
                   (molecule_graph("C1CCC1"), molecule_graph("CO"), 1)]
        batch, _, targets = collate_with_structure(samples)
        model = MolBridge(**self.args, structure_supervision=True).eval()
        head = model.structure_head
        with torch.no_grad():
            head.bias.copy_(torch.arange(3.)[:, None])
            scores, predictions = model(batch, predict_structure=True)
            expected_counts, expected_targets = [], []
            # 逐个药物独立做传播，用同一个 W 和各轮的偏置手算预测值。
            for side in (0, 1):
                for sample in samples:
                    graph = sample[side]
                    atoms = model.atom_encoder(graph.features[None])
                    counts = []
                    for t, block in enumerate(model.blocks):
                        atoms = block(atoms, graph.bonds[None])
                        counts.append(atoms[0] @ head.projection.weight.T + t)
                    expected_counts.append(torch.stack(counts, dim=1))
                    expected_targets.append(graph.hop_counts)
            torch.testing.assert_close(targets, torch.cat(expected_targets))
            torch.testing.assert_close(predictions, torch.cat(expected_counts))
            self.assertEqual(predictions.shape, (10, 3, 44))
            with patch.object(head, "forward", side_effect=AssertionError("推理不应执行辅助头")):
                torch.testing.assert_close(model(batch), scores, atol=0, rtol=0)

    def test_smooth_l1_sums_elements_and_averages_atoms_and_hops(self):
        targets = torch.zeros(2, 3, 44)
        targets[0, 0, 0] = 2
        predictions = torch.zeros_like(targets)
        predictions[0, 0, 0] = 0.5
        predictions[0, 0, 1] = -0.5
        predictions[1, 2, 3] = 1
        self.assertAlmostEqual(structure_loss(predictions, targets).item(), (1 + 0.125 + 0.5) / 6)

    def test_no_direct_supervision_on_scale_zero_or_padding(self):
        samples = [(molecule_graph("N"), molecule_graph("N"), 0),
                   (molecule_graph("CO"), molecule_graph("C"), 1)]
        batch, _, _ = collate_with_structure(samples)
        left, _ = assemble_drugs(batch)
        # 把各轮视作互相独立的叶节点，以隔离预测头直接传来的梯度。
        scales = torch.randn(2, 4, 2, 8, requires_grad=True)
        head = StructureHead(8, 3)
        head(scales, left).sum().backward()
        active = scales.grad.abs().sum(dim=-1) > 0
        self.assertFalse(active[:, 0].any())
        torch.testing.assert_close(active[:, 1:], (~left.padding_mask)[:, None].expand(-1, 3, -1))

    def test_structure_loss_alone_updates_encoder_and_all_blocks(self):
        batch, _, targets = collate_with_structure([(molecule_graph("NCCO"), molecule_graph("CN"), 0)])
        model = MolBridge(**self.args, structure_supervision=True)
        _, predictions = model(batch, predict_structure=True)
        structure_loss(predictions, targets).backward()
        for parameter in (model.structure_head.projection.weight, model.atom_encoder[0].weight,
                          *(block.ffn[0].weight for block in model.blocks)):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        self.assertTrue((model.structure_head.bias.grad.abs().sum(dim=1) > 0).all())
        self.assertTrue(all(p.grad is None for p in model.classifier.parameters()))
        self.assertTrue(all(p.grad is None for p in model.cross_attention.parameters()))

    def test_head_preserves_initialization_and_training_dropout(self):
        batch, _, _ = collate_with_structure([(molecule_graph("CCO"), molecule_graph("CN"), 0)])
        torch.manual_seed(42)
        original = MolBridge(**self.args)
        expected = original(batch)
        rng = torch.get_rng_state()
        torch.manual_seed(42)
        model = MolBridge(**self.args, structure_supervision=True)
        scores, _ = model(batch, predict_structure=True)
        torch.testing.assert_close(scores, expected, rtol=0, atol=0)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
