"""验证 OPT-001/1 的静态图、跨药边权与梯度。"""

import math
import unittest

import torch

from method.data.molecule import molecule_graph
from method.data.motif import MotifPairBatch, molecule_motifs
from method.model import MolBridge, assemble_pair


class MotifGraphTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.args = dict(num_classes=3, hidden_dim=8, ffn_dim=16, num_heads=2, num_layers=3,
                         classifier_dim=8, dropout=0.0, use_learned_graph=False)
        self.model = MolBridge(**self.args, use_motif_graph=True)
        self.samples = [(molecule_motifs("CCCOCC"), molecule_motifs("CCOCC")),
                        (molecule_motifs("C"), molecule_motifs("O"))]
        self.batch = MotifPairBatch.from_pairs(self.samples)

    def test_brics_keeps_bonds_and_links_cut_fragments(self):
        molecule = self.samples[0][0]
        original = molecule_graph("CCCOCC").to_edges()
        for actual, expected in zip(molecule.atoms, original, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(sorted(molecule.motif_sizes.tolist()), [1, 2, 3])
        center, = (molecule.motif_sizes == 1).nonzero(as_tuple=True)[0].tolist()
        neighbors = set(range(3)) - {center}
        expected_edges = {(center, n) for n in neighbors} | {(n, center) for n in neighbors}
        self.assertEqual(set(map(tuple, molecule.motif_bond_index.T.tolist())), expected_edges)
        row, col = original.bond_index
        actual_cuts = {(int(molecule.atom_to_motif[a]), int(molecule.atom_to_motif[b]))
                       for a, b in zip(row, col, strict=True) if molecule.atom_to_motif[a] != molecule.atom_to_motif[b]}
        self.assertEqual(actual_cuts, expected_edges)
        single = molecule_motifs("c1ccccc1")
        self.assertEqual(single.motif_sizes.tolist(), [6])
        self.assertEqual(tuple(single.motif_bond_index.shape), (2, 0))

    def test_shared_initialization_and_rng_match_bond_baseline(self):
        current_rng = torch.random.get_rng_state()
        torch.manual_seed(42)
        baseline = MolBridge(**self.args)
        torch.testing.assert_close(torch.random.get_rng_state(), current_rng, rtol=0, atol=0)
        for name, expected in baseline.state_dict().items():
            torch.testing.assert_close(self.model.state_dict()[name], expected, rtol=0, atol=0)

    def test_hierarchy_and_bidirectional_attention_match_reference(self):
        features, bonds, atom_padding, flat_atom = assemble_pair(self.batch.atoms)
        atoms = self.model.atom_encoder(features)
        nodes, adjacency, real_indices = self.model.motif_graph(atoms, bonds, flat_atom, self.batch)
        atom_width = atoms.size(1)
        width = nodes.size(1)
        expected = torch.zeros_like(adjacency)
        expected[:, :atom_width, :atom_width] = bonds
        true_nodes = torch.zeros(nodes.shape[:2], dtype=torch.bool)
        true_nodes[:, :atom_width] = ~atom_padding
        for pair_idx, (left, right) in enumerate(self.samples):
            atom_start, motif_start = 0, atom_width
            sides = []
            for molecule in (left, right):
                motif_end = motif_start + len(molecule.motif_sizes)
                sides.append(slice(motif_start, motif_end))
                true_nodes[pair_idx, motif_start:motif_end] = True
                axis = torch.arange(motif_start, motif_end)
                expected[pair_idx, axis, axis] = 1
                row, col = molecule.motif_bond_index
                expected[pair_idx, row + motif_start, col + motif_start] = 1
                for motif, size in enumerate(molecule.motif_sizes):
                    members = (molecule.atom_to_motif == motif).nonzero(as_tuple=True)[0] + atom_start
                    self.assertEqual(len(members), size.item())
                    index = motif_start + motif
                    torch.testing.assert_close(nodes[pair_idx, index], atoms[pair_idx, members].mean(dim=0))
                    expected[pair_idx, index, members] = 1
                    expected[pair_idx, members, index] = 1
                atom_start += len(molecule.atoms.features)
                motif_start = motif_end
            for target, source in (sides, sides[::-1]):
                query = self.model.motif_graph.edge_qk(nodes[pair_idx, target])[:, :8].view(-1, 2, 4)
                key = self.model.motif_graph.edge_qk(nodes[pair_idx, source])[:, 8:].view(-1, 2, 4)
                scores = torch.einsum("ihd,jhd->hij", query, key) / math.sqrt(4)
                expected[pair_idx, target, source] = scores.softmax(dim=-1).mean(dim=0)
        torch.testing.assert_close(adjacency, expected)
        torch.testing.assert_close(real_indices.sort().values, true_nodes.flatten().nonzero(as_tuple=True)[0])
        torch.testing.assert_close(nodes[:, :atom_width], atoms, rtol=0, atol=0)
        self.assertEqual(width, atom_width + self.batch.max_motifs)

    def test_edge_gradient_reaches_atom_encoder(self):
        features, bonds, _, flat_atom = assemble_pair(self.batch.atoms)
        atoms = self.model.atom_encoder(features)
        _, adjacency, _ = self.model.motif_graph(atoms, bonds, flat_atom, self.batch)
        receiver = atoms.size(1)
        sender = receiver + int(self.batch.left_motifs[0])
        gradients = torch.autograd.grad(adjacency[0, receiver, sender], (
            self.model.motif_graph.edge_qk.weight, self.model.atom_encoder[0].weight,
        ))
        for gradient in gradients:
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum().item(), 0)

    def test_swapped_drugs_and_batch_padding_preserve_prediction(self):
        self.model.eval()
        left, right = self.samples[0]
        with torch.inference_mode():
            alone = self.model(MotifPairBatch.from_pairs([(left, right)]))
            swapped = self.model(MotifPairBatch.from_pairs([(right, left)]))
            mixed = self.model(self.batch)
        torch.testing.assert_close(alone, swapped)
        torch.testing.assert_close(alone, mixed[:1])
        short = MotifPairBatch.from_pairs([self.samples[1]])
        with torch.inference_mode():
            torch.testing.assert_close(self.model(short), mixed[1:])
