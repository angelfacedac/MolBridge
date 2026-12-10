"""验证跨药全连的分组计算、逐轮路由及与化学键对照的共享权重。"""

import unittest

import torch

from method.data import collate_pairs, molecule_graph
from method.expert_routing import ExpertRouting, drug_atom_masks
from method.model import MolBridge, assemble_pair
from method.train import batch_loss


class ExpertRoutingTest(unittest.TestCase):
    def setUp(self):
        rows = [(molecule_graph("CO"), molecule_graph("N"), 0),
                (molecule_graph("C"), molecule_graph("CCCO"), 1)]
        self.batch, self.labels = collate_pairs(rows)

    def test_group_mean_matches_explicit_bidirectional_graph(self):
        _, bonds, padding, _ = assemble_pair(self.batch)
        masks = drug_atom_masks(self.batch, padding)
        expected_masks = torch.tensor([
            [[True, True, False, False, False], [False, False, True, False, False]],
            [[True, False, False, False, False], [False, True, True, True, True]],
        ])
        torch.testing.assert_close(masks, expected_masks)

        router = ExpertRouting(hidden_dim=2, num_layers=2)
        with torch.no_grad():
            router.router.weight.copy_(torch.tensor([[0.5, 0, 0, 0], [0, 0, 0, 2.0]]))
            router.router.bias.zero_()
        atoms = torch.arange(20, dtype=torch.float32).reshape(2, 5, 2) / 8
        atoms[padding] = 1024  # 补位应在两种消息里都被忽略。
        atoms.requires_grad_()
        cross = torch.zeros_like(bonds)
        cross[0, :2, 2:3], cross[0, 2:3, :2] = 1.0, 0.5
        cross[1, :1, 1:5], cross[1, 1:5, :1] = 0.25, 1.0

        weights = router.routing_weights(atoms, step=1)
        self.assertFalse(torch.equal(weights[:, :1], weights[:, 1:2]))
        self.assertFalse(torch.equal(weights, router.routing_weights(atoms, step=0)))
        torch.testing.assert_close(weights.sum(dim=-1), torch.ones_like(padding, dtype=atoms.dtype))

        actual = router(atoms, bonds, masks, 1)
        expected = (weights[..., :1] * (bonds @ router.bond_expert(atoms))
                    + weights[..., 1:] * (cross @ router.cross_expert(atoms)))
        torch.testing.assert_close(actual, expected)

        inputs = (atoms, *router.parameters())
        actual_gradients = torch.autograd.grad(actual.square().sum(), inputs)
        expected_gradients = torch.autograd.grad(expected.square().sum(), inputs)
        for observed, reference in zip(actual_gradients, expected_gradients, strict=True):
            torch.testing.assert_close(observed, reference, rtol=1e-5, atol=1e-6)

    def test_shared_parameters_and_gradients_in_three_rounds(self):
        params = dict(num_classes=2, hidden_dim=8, ffn_dim=16, classifier_dim=8, num_layers=3,
                      num_heads=2, dropout=0.0, use_learned_graph=False)
        torch.manual_seed(42)
        baseline = MolBridge(**params)
        baseline_rng = torch.get_rng_state()
        torch.manual_seed(42)
        model = MolBridge(**params, use_expert_routing=True)
        torch.testing.assert_close(torch.get_rng_state(), baseline_rng)
        for name, weight in baseline.state_dict().items():
            torch.testing.assert_close(model.state_dict()[name], weight, rtol=0, atol=0)

        observed_rounds = []
        experts = model.expert_routing
        with experts.register_forward_pre_hook(lambda _, inputs: observed_rounds.append(inputs[-1])):
            scores = model(self.batch)
        self.assertEqual(observed_rounds, [0, 1, 2])
        self.assertEqual(scores.shape, (2, 2))
        batch_loss(scores, self.labels).backward()
        for name, weight in (*experts.named_parameters(), ("atom_encoder", model.atom_encoder[0].weight)):
            self.assertTrue(torch.isfinite(weight.grad).all(), name)
            self.assertGreater(weight.grad.abs().sum().item(), 0, name)
