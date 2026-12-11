"""核对跨药边权、无自环化学键消息和逐轮拼接。"""

import math
import unittest

import torch

from method.data import collate_pairs, molecule_graph
from method.model import MolBridge, assemble_pair, cross_drug_mask
from method.train import batch_loss


class CrossAttentionTests(unittest.TestCase):
    def setUp(self):
        rows = [(molecule_graph("CO"), molecule_graph("N"), 0),
                (molecule_graph("C"), molecule_graph("CCCO"), 1)]
        self.batch, self.labels = collate_pairs(rows)

    def test_attention_matches_explicit_opposite_atom_weights(self):
        _, _, padding, _ = assemble_pair(self.batch)
        mask = cross_drug_mask(self.batch, padding)
        model = MolBridge(2, hidden_dim=2, ffn_dim=4, num_layers=1)
        with torch.no_grad():
            model.cross_qk.weight.copy_(torch.eye(2).repeat(2, 1))
            model.cross_qk.bias.zero_()
        atoms = torch.arange(20, dtype=torch.float32).reshape(2, 5, 2) / 8
        atoms[padding] = 1024
        actual = model.cross_messages(atoms, mask, ~mask.any(dim=-1, keepdim=True))

        expected = torch.zeros_like(atoms)
        opposite = [
            [(2,), (2,), (0, 1), (), ()],
            [(1, 2, 3, 4), (0,), (0,), (0,), (0,)],
        ]
        expected_mask = torch.zeros_like(mask)
        for pair_index, receivers in enumerate(opposite):
            for i, neighbors in enumerate(receivers):
                if neighbors:
                    expected_mask[pair_index, i, list(neighbors)] = True
                    senders = atoms[pair_index, list(neighbors)]
                    scores = (senders @ atoms[pair_index, i]) / math.sqrt(2)
                    expected[pair_index, i] = scores.softmax(dim=0) @ senders
        torch.testing.assert_close(mask, expected_mask)
        torch.testing.assert_close(actual, expected)

    def test_three_rounds_use_current_atoms_and_separate_messages(self):
        torch.manual_seed(42)
        model = MolBridge(2, hidden_dim=8, ffn_dim=16, classifier_dim=8, num_layers=3, dropout=0.0)
        _, bonds, padding, _ = assemble_pair(self.batch)
        bonds.diagonal(dim1=-2, dim2=-1).zero_()
        mask = cross_drug_mask(self.batch, padding)
        no_neighbors = ~mask.any(dim=-1, keepdim=True)
        round_atoms, round_inputs = [], []

        def record_atoms(_module, inputs):
            round_atoms.append(inputs[0].detach())

        def record_inputs(_module, inputs):
            round_inputs.append(inputs[0].detach())

        with model.cross_qk.register_forward_pre_hook(record_atoms):
            for block in model.blocks:
                self.addCleanup(block.ffn.register_forward_pre_hook(record_inputs).remove)
            scores = model(self.batch)
        self.assertEqual(len(round_atoms), 3)
        self.assertEqual(len({id(block.ffn[0].weight) for block in model.blocks}), 3)

        with torch.no_grad():
            for step, (atoms, inputs) in enumerate(zip(round_atoms, round_inputs, strict=True)):
                with self.subTest(step=step):
                    current, chemical, cross = inputs.split(8, dim=-1)
                    torch.testing.assert_close(current, atoms[~padding])
                    torch.testing.assert_close(chemical, (bonds @ atoms)[~padding])
                    expected_cross = model.cross_messages(atoms, mask, no_neighbors)
                    torch.testing.assert_close(cross, expected_cross[~padding])
        batch_loss(scores, self.labels).backward()
        query_gradient, key_gradient = model.cross_qk.weight.grad.chunk(2, dim=0)
        for gradient in (query_gradient, key_gradient, *(block.ffn[0].weight.grad for block in model.blocks)):
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum().item(), 0)
