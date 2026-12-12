"""验证固定跨药边、掩码传播以及和拓扑统计的对齐。"""

import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from method.data import DrugPairBatch, molecule_graph
from method.data.cross_edges import cross_edge_indices
from method.model import MolBridge, assemble_drugs
from method.topology import pair_topology
from method.train import batch_loss


class CrossEdgeDensityTest(unittest.TestCase):
    def setUp(self):
        self.left = molecule_graph("CCCCCCCCCC").to_edges()
        self.right = molecule_graph("CCCCCCCCCO").to_edges()
        self.pair = (self.left, self.right)
        self.args = dict(num_classes=2, hidden_dim=8, ffn_dim=16, classifier_dim=8, dropout=0.0,
                         cross_propagation="joint")

    def test_fixed_edge_order_shared_by_all_densities_and_batch_positions(self):
        previous = set()
        torch_rng = torch.random.get_rng_state()
        for density, count in ((0, 0), (0.01, 1), (0.05, 5), (0.07, 7), (0.2, 20), (0.5, 50), (1, 100)):
            selected = cross_edge_indices(*self.pair, density, 42)
            current = set(map(tuple, selected.T.tolist()))
            self.assertEqual(len(current), count)
            self.assertTrue(previous <= current)
            previous = current
        torch.testing.assert_close(torch_rng, torch.random.get_rng_state())

        one = DrugPairBatch.from_pairs([self.pair], cross_edge_density=0.2, cross_edge_seed=5)
        other = (molecule_graph("CCCCCCCCCCCC").to_edges(), molecule_graph("N").to_edges())
        mixed = DrugPairBatch.from_pairs([other, self.pair], cross_edge_density=0.2, cross_edge_seed=5)
        reversed_pair = DrugPairBatch.from_pairs([self.pair[::-1]], cross_edge_density=0.2, cross_edge_seed=5)
        mask = mixed.cross_edges.indices[0] == 1
        first = one.cross_edges.indices[1:]
        torch.testing.assert_close(first, mixed.cross_edges.indices[1:, mask])
        torch.testing.assert_close(first.flip(0), reversed_pair.cross_edges.indices[1:])
        np.testing.assert_array_equal(first.numpy(), cross_edge_indices(*self.pair, 0.2, 5))
        self.assertFalse(torch.equal(first, torch.from_numpy(cross_edge_indices(*self.pair, 0.2, 42))))

    def test_sparse_attention_renormalizes_and_zeroes_empty_rows(self):
        model = MolBridge(2, hidden_dim=2, cross_propagation="joint", cross_edge_density=0.5)
        with torch.no_grad():
            for projection in (model.query, model.key):
                projection.weight.copy_(torch.eye(2))
                projection.bias.zero_()
        receivers = torch.tensor([[[1., 0.], [0., 1.], [1., 1.]]], requires_grad=True)
        senders = torch.tensor([[[1., 0.], [0., 2.], [1., 1.], [100., 100.]]], requires_grad=True)
        padding = torch.tensor([[False, False, False, True]])
        edges = torch.tensor([[[True, True, False, True],
                               [False, False, True, False],
                               [False, False, False, False]]])
        messages = model.cross_messages(receivers, senders, padding, edges)
        weight = math.exp(1 / math.sqrt(2))
        torch.testing.assert_close(messages, torch.tensor(
            [[[weight / (weight + 1), 2 / (weight + 1)], [1., 1.], [0., 0.]]],
        ))
        messages.sum().backward()
        self.assertTrue(torch.isfinite(senders.grad).all())
        self.assertTrue(torch.isfinite(receivers.grad).all())
        torch.testing.assert_close(senders.grad[0, 3], torch.zeros(2))
        torch.testing.assert_close(receivers.grad[0, 2], torch.zeros(2))

    def test_zero_density_uses_only_bonds_and_queries_are_skipped(self):
        batch = DrugPairBatch.from_pairs([self.pair, (self.left, molecule_graph("OO").to_edges())])
        model = MolBridge(**self.args, cross_edge_density=0)
        drug_states = []
        with torch.inference_mode(), patch.object(model, "cross_messages", wraps=model.cross_messages) as cross:
            actual = model(batch)
            for drug in assemble_drugs(batch):
                atoms = model.atom_encoder(drug.features)
                readout = atoms
                for block in model.blocks:
                    atoms = block(atoms, drug.bonds @ atoms, drug.real_indices)
                    readout = readout + atoms
                drug_states.append(readout.masked_fill(drug.padding_mask[..., None], 0).sum(dim=1))
            torch.testing.assert_close(actual, model.classifier(drug_states[0] + drug_states[1]), rtol=0, atol=0)
            cross.assert_not_called()

    def test_joint_sparse_reuses_transposed_edges_and_supports_backward(self):
        other = (molecule_graph("CCCCCCCCCCCC").to_edges(), molecule_graph("CC").to_edges())
        batch = DrugPairBatch.from_pairs([self.pair, other], cross_edge_density=0.2)
        model = MolBridge(**self.args, cross_edge_density=0.2)
        with patch.object(model, "cross_messages", wraps=model.cross_messages) as cross:
            scores = model(batch.to(torch.device("cpu")))
        self.assertEqual(cross.call_count, 2 * len(model.blocks))
        expected = torch.zeros((2, 12, 10), dtype=torch.bool)
        expected[tuple(batch.cross_edges.indices)] = True
        for step, call in enumerate(cross.call_args_list):
            torch.testing.assert_close(call.args[-1], expected if step % 2 == 0 else expected.transpose(-2, -1))
        self.assertFalse(torch.equal(cross.call_args_list[0].args[0], cross.call_args_list[2].args[0]))
        batch_loss(scores, torch.tensor([0, 1])).backward()
        for layer in (model.query, model.key):
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)

        with self.assertRaisesRegex(ValueError, "相同密度和种子"):
            MolBridge(**self.args, cross_edge_density=0.2, cross_edge_seed=7)(batch)
        with self.assertRaisesRegex(ValueError, "cross_edge_density"):
            MolBridge(**self.args, cross_edge_density=1.1)
        with self.assertRaisesRegex(ValueError, "joint"):
            MolBridge(2, cross_edge_density=0.2)

    def test_shortest_paths_and_round_coverage(self):
        def chain(size):
            # 连续编号的链，便于手算距离。
            indices = torch.arange(size)
            adjacency = (indices[:, None] - indices[None, :]).abs() <= 1
            return molecule_graph("C" * size)._replace(bonds=adjacency.float()).to_edges()

        with patch("method.topology.cross_edge_indices", return_value=np.array([[0, 4], [0, 0]])):
            topology = pair_topology(chain(5), chain(3), [0.2], 42)[0.2]
        self.assertEqual(topology, {
            "realized_density": 2 / 15, "shortened_ratio": 1 / 13, "newly_within_3": 1,
            "coverage_round_1": 3 / 8, "coverage_round_2": 6 / 8, "coverage_round_3": 1,
        })

        graphs = (chain(5), chain(3))
        actual = pair_topology(*graphs, [0, 0.01, 0.05, 0.2, 1], 42)
        self.assertEqual(set(actual[0].values()), {0})
        for metric in actual[1]:
            values = [row[metric] for row in actual.values()]
            self.assertEqual(values, sorted(values))
        self.assertEqual(actual[1]["coverage_round_1"], 1)
        single = pair_topology(chain(1), chain(1), [0, 1], 42)
        self.assertIsNone(single[0]["shortened_ratio"])
        self.assertIsNone(single[1]["newly_within_3"])
