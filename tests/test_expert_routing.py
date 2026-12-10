"""验证 motif 三路聚合、逐轮边权和回传到原子的时序。"""

import math
import unittest
from unittest.mock import patch

import torch

from method.data import MotifPairBatch, molecule_graph, molecule_motifs
from method.model import MolBridge, assemble_pair
from method.motif_graph import assemble_motif_graph
from method.train import batch_loss


class MotifRoutingTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = MolBridge(2, hidden_dim=8, ffn_dim=16, classifier_dim=8,
                               num_layers=3, num_heads=2, dropout=0.0).eval()
        self.routing = self.model.expert_routing
        self.samples = [(molecule_motifs("CCCOCC"), molecule_motifs("CCOCC")),
                        (molecule_motifs("C"), molecule_motifs("O"))]
        self.batch = MotifPairBatch.from_pairs(self.samples)
        self.graph = assemble_motif_graph(self.batch)
        features, self.bonds, _, self.flat_atom = assemble_pair(self.batch.atoms)
        self.features = features

    def test_brics_preserves_atom_graph_and_cut_bonds(self):
        graph = self.samples[0][0]
        torch.testing.assert_close(graph.atoms, molecule_graph("CCCOCC").to_edges(), atol=0, rtol=0)
        self.assertEqual(sorted(graph.motif_sizes.tolist()), [1, 2, 3])
        center, = (graph.motif_sizes == 1).nonzero(as_tuple=True)[0].tolist()
        neighbors = set(range(3)) - {center}
        expected = {(center, n) for n in neighbors} | {(n, center) for n in neighbors}
        self.assertEqual(set(map(tuple, graph.motif_bond_index.T.tolist())), expected)
        single = molecule_motifs("c1ccccc1")
        self.assertEqual(single.motif_sizes.tolist(), [6])
        self.assertEqual(tuple(single.motif_bond_index.shape), (2, 0))

    def dense_reference_graphs(self, motifs):
        # 按分子逐段画出三类边，用作紧凑索引实现的独立对照。
        members = torch.zeros(len(self.samples), self.batch.max_motifs, self.batch.atoms.max_atoms)
        intra = torch.zeros_like(self.graph.intra_bonds)
        cross = torch.zeros_like(intra)
        for pair, sample in enumerate(self.samples):
            atom_start = motif_start = 0
            sides = []
            for molecule in sample:
                atom_end = atom_start + len(molecule.atoms.features)
                motif_end = motif_start + len(molecule.motif_sizes)
                sides.append(slice(motif_start, motif_end))
                row, col = molecule.motif_bond_index
                intra[pair, row + motif_start, col + motif_start] = 1
                nodes = torch.arange(motif_start, motif_end)
                intra[pair, nodes, nodes] = 1
                members[pair, molecule.atom_to_motif + motif_start, torch.arange(atom_start, atom_end)] = 1
                atom_start, motif_start = atom_end, motif_end
            for receiving, sending in (sides, sides[::-1]):
                query = self.routing.edge_qk(motifs[pair, receiving])[:, :8].reshape(-1, 2, 4)
                key = self.routing.edge_qk(motifs[pair, sending])[:, 8:].reshape(-1, 2, 4)
                logits = torch.einsum("ihd,jhd->hij", query, key) / math.sqrt(4)
                cross[pair, receiving, sending] = logits.softmax(dim=-1).mean(dim=0)
        return members, intra, cross

    def test_three_experts_and_graph_match_dense_reference(self):
        atoms = torch.randn(*self.features.shape[:2], 8, requires_grad=True)
        motifs = torch.randn(*self.graph.valid.shape, 8, requires_grad=True)
        members, intra, cross = self.dense_reference_graphs(motifs)
        torch.testing.assert_close(self.graph.intra_bonds, intra, atol=0, rtol=0)
        torch.testing.assert_close(self.routing.cross_edges(motifs, self.graph), cross)

        expert_messages = (
            intra @ self.routing.intra_expert(motifs),
            members @ self.routing.atom_expert(atoms),
            cross @ self.routing.cross_expert(motifs),
        )
        weights = self.routing.router(torch.cat((motifs, *expert_messages), dim=-1)).softmax(dim=-1)
        expected = (torch.stack(expert_messages, dim=-1) * weights.unsqueeze(-2)).sum(dim=-1)
        expected = expected.masked_fill(~self.graph.valid.unsqueeze(-1), 0)
        actual = self.routing(atoms, motifs, self.graph, self.flat_atom)
        torch.testing.assert_close(actual, expected)

        inputs = (atoms, motifs, *self.routing.parameters())
        actual_grads = torch.autograd.grad(actual.square().sum(), inputs)
        expected_grads = torch.autograd.grad(expected.square().sum(), inputs)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
            torch.testing.assert_close(actual_grad, expected_grad, atol=1e-6, rtol=1e-5)

    def test_zero_initial_state_and_qk_is_recomputed_each_round(self):
        qk_inputs, router_inputs = [], []
        self.addCleanup(self.routing.edge_qk.register_forward_pre_hook(
            lambda _layer, args: qk_inputs.append(args[0].detach().clone())).remove)
        self.addCleanup(self.routing.router.register_forward_pre_hook(
            lambda _layer, args: router_inputs.append(args[0].detach().clone())).remove)
        scores = self.model(self.batch)
        self.assertEqual(len(qk_inputs), 3)
        self.assertEqual(len(router_inputs), 3)
        first_state, intra, atom, cross = router_inputs[0].chunk(4, dim=-1)
        for values in (qk_inputs[0], first_state, intra, cross):
            self.assertEqual(values.count_nonzero().item(), 0)
        self.assertGreater(atom.count_nonzero().item(), 0)
        self.assertGreater(qk_inputs[1].count_nonzero().item(), 0)
        self.assertFalse(torch.equal(qk_inputs[1], qk_inputs[2]))
        for expert in (self.routing.intra_expert, self.routing.atom_expert, self.routing.cross_expert):
            self.assertIsNone(expert.bias)
        batch_loss(scores, torch.tensor([0, 1])).backward()
        for layer in (self.routing.edge_qk, self.routing.router, self.routing.intra_expert,
                      self.routing.atom_expert, self.routing.cross_expert, self.model.atom_encoder[0]):
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)

    def test_atom_messages_and_cross_drug_information_timing(self):
        atom_width = self.batch.atoms.max_atoms
        atoms_by_round = []
        members, _, _ = self.dense_reference_graphs(torch.zeros(*self.graph.valid.shape, 8))

        def check_atom_messages(_module, args):
            nodes, messages, _ = args
            atoms, motifs = nodes[:, :atom_width], nodes[:, atom_width:]
            expected = self.bonds @ atoms + members.transpose(1, 2) @ motifs
            torch.testing.assert_close(messages[:, :atom_width], expected)

        def record_atom_states(_module, _args, nodes):
            atoms_by_round.append(nodes[:, :atom_width].clone())

        for block in self.model.blocks:
            self.addCleanup(block.register_forward_pre_hook(check_atom_messages).remove)
            self.addCleanup(block.register_forward_hook(record_atom_states).remove)
        with torch.inference_mode():
            self.model(self.batch)
            actual = atoms_by_round.copy()
            atoms_by_round.clear()
            with patch.object(self.routing, "cross_edges", return_value=torch.zeros_like(self.graph.intra_bonds)):
                self.model(self.batch)
        for after, without_cross in zip(actual[:2], atoms_by_round[:2], strict=True):
            torch.testing.assert_close(after, without_cross, atol=0, rtol=0)
        self.assertGreater((actual[2] - atoms_by_round[2]).abs().max().item(), 1e-5)

    def test_swapped_drugs_and_batch_padding_preserve_prediction(self):
        left, right = self.samples[0]
        with torch.inference_mode():
            alone = self.model(MotifPairBatch.from_pairs([(left, right)]))
            swapped = self.model(MotifPairBatch.from_pairs([(right, left)]))
            mixed = self.model(self.batch)
            short = self.model(MotifPairBatch.from_pairs([self.samples[1]]))
        torch.testing.assert_close(alone, swapped)
        torch.testing.assert_close(alone, mixed[:1])
        torch.testing.assert_close(short, mixed[1:])
