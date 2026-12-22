"""桥边、两种逐步决策的动作概率和两个网络的梯度边界。"""

import math
import unittest
from copy import deepcopy
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from method.cut_analysis import PredictorCuts, matched_random_cuts
from method.data import collate_pairs, molecule_graph
from method.model import MolBridge, assemble_pair
from method.policy import BridgePolicy, Rollout, UnifiedBridgePolicy, cut_bridges
from method.train import batch_loss, evaluate, train_epoch, train_policy_epoch


def make_batch(*pairs):
    return collate_pairs([(molecule_graph(a), molecule_graph(b), 0) for a, b in pairs])[0]


class UnifiedBridgePolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = UnifiedBridgePolicy(hidden_dim=8, ffn_dim=16)
        self.batch = make_batch(("CCC", "CO"))  # 左边两条桥，右边一条桥。
        self.graph = assemble_pair(self.batch)

    def test_predictor_sampling_has_its_own_reproducible_random_stream(self):
        state = torch.get_rng_state()
        rng = torch.Generator().manual_seed(43)
        cuts = PredictorCuts("cpu", generator=rng)
        expected_rng = torch.Generator().manual_seed(43)
        for _ in range(2):
            before = rng.get_state()
            ref = self.policy(self.batch, self.graph, sample=True, generator=expected_rng)
            graph = cuts.apply(self.policy, self.batch)
            torch.testing.assert_close(graph.bonds, ref.graph.bonds)
            self.assertFalse(torch.equal(rng.get_state(), before))
            self.assertTrue(torch.equal(rng.get_state(), expected_rng.get_state()))
        self.assertTrue(torch.equal(torch.get_rng_state(), state))

    def test_predictor_step_uses_sampled_graph_and_freezes_policy(self):
        # 第一个药对切掉右侧桥，第二个直接 STOP，第三个无桥。对照手工切图的参数更新。
        torch.manual_seed(42)
        model = MolBridge(3, hidden_dim=8, ffn_dim=16, num_layers=1, dropout=0.,
                          use_learned_graph=False, pair_readout="concat")
        reference = deepcopy(model)
        frozen = deepcopy(self.policy.state_dict())
        samples = [(molecule_graph(a), molecule_graph(b), y)
                   for a, b, y in [("CCC", "CO", 0), ("CC", "N", 1), ("C1CC1", "O", 2)]]
        loader = DataLoader(samples, batch_size=3, collate_fn=collate_pairs)
        batch, labels = next(iter(loader))
        removed = torch.zeros_like(batch.bridges[:, :, 0], dtype=torch.bool)
        removed[0, 2] = True
        expected = cut_bridges(assemble_pair(batch), batch.bridges, removed)
        loss = batch_loss(reference(batch, expected), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.)
        torch.optim.SGD(reference.parameters(), lr=0.1).step()

        cuts = PredictorCuts("cpu", generator=torch.Generator().manual_seed(43))
        actions = [torch.tensor([[3], [0], [0]]), torch.zeros(3, 1, dtype=torch.long)]
        with patch("torch.multinomial", side_effect=actions) as draw:
            actual = train_epoch(model, loader, torch.optim.SGD(model.parameters(), lr=0.1), "cpu",
                                 clip_norm=1., policy=self.policy, cuts=cuts)
        self.assertEqual(draw.call_count, 2)
        self.assertFalse(draw.call_args.args[0].requires_grad)
        self.assertEqual(cuts.cut_pairs.item(), 1)
        self.assertAlmostEqual(actual, loss.item())
        torch.testing.assert_close(model.state_dict(), reference.state_dict(), atol=0, rtol=0)
        self.assertTrue(all(p.grad is None for p in self.policy.parameters()))
        torch.testing.assert_close(self.policy.state_dict(), frozen, atol=0, rtol=0)

    def test_sample_one_action_per_step_and_match_path_gradient(self):
        # 第一步四个动作等分，采样切右侧桥。第二步该桥即使得分最高也要排除。
        scores = torch.tensor([[0., 0., 0., 0.], [1., 2., 3., 100.]], requires_grad=True)

        def rescore(batch, current, step):
            self.assertEqual((self.graph.bonds - current.bonds).sum().item(), 2 * step)
            return scores[step, :1], scores[step:step + 1, 1:]

        with patch.object(self.policy, "scores", side_effect=rescore), \
                patch("torch.multinomial", side_effect=[torch.tensor([[3]]), torch.tensor([[0]])]) as draw:
            path = self.policy(self.batch, self.graph, sample=True)
        self.assertEqual(path.removed.tolist(), [[False, False, True]])
        self.assertEqual(draw.call_count, 2)
        first = scores[0].softmax(0)
        second = scores[1, :3].softmax(0)
        torch.testing.assert_close(draw.call_args_list[0].args[0][0], first)
        torch.testing.assert_close(draw.call_args_list[1].args[0][0], torch.cat((second, torch.zeros(1))))
        reference = (first[3] * second[0]).log()
        torch.testing.assert_close(path.log_prob[0], reference)
        torch.testing.assert_close(torch.autograd.grad(path.log_prob.sum(), scores),
                                   torch.autograd.grad(reference, scores))

    def test_greedy_compares_stop_with_each_edge(self):
        # 第一步 STOP 得分为正但输给桥边。第二步 STOP 概率小于 50% 却排第一。
        steps = [(torch.tensor([1.]), torch.tensor([[0., 2., 0.]])),
                 (torch.tensor([0.1]), torch.tensor([[0., 99., 0.]]))]
        with patch.object(self.policy, "scores", side_effect=steps):
            path = self.policy(self.batch, self.graph)
        self.assertEqual(path.removed.tolist(), [[False, True, False]])
        expected = (torch.tensor([1., 0., 2., 0.]).log_softmax(0)[2]
                    + torch.tensor([0.1, 0., 0.]).log_softmax(0)[0])
        torch.testing.assert_close(path.log_prob[0], expected)

        with patch.object(self.policy, "scores", return_value=(torch.zeros(1), torch.zeros(1, 3))):
            tied = self.policy(self.batch, self.graph)
        self.assertFalse(tied.removed.any())
        self.assertAlmostEqual(tied.log_prob.item(), -math.log(4), places=6)

    def test_padding_and_forced_end_do_not_add_actions(self):
        batch = make_batch(("C1CC1", "O"), ("CC", "N"), ("CCCCC", "CCC"))
        # 给补位极高的分数，确认无桥、只剩一条桥及触及上限的药对分别处理。
        edges = torch.where(batch.bridges[:, :, 0] < 0, 100., 1.).requires_grad_()
        stops = torch.zeros(3, requires_grad=True)
        with patch.object(self.policy, "scores", return_value=(stops, edges)):
            path = self.policy(batch, assemble_pair(batch))
        self.assertEqual(path.removed.sum(1).tolist(), [0, 1, 4])
        self.assertFalse(path.removed[batch.bridges[:, :, 0] < 0].any())

        def log_cut(n):
            return -math.log(n + math.exp(-1))

        expected = [0., log_cut(1), sum(log_cut(n) for n in (6, 5, 4, 3))]
        torch.testing.assert_close(path.log_prob, torch.tensor(expected))
        path.log_prob.sum().backward()
        self.assertEqual(stops.grad[0].item(), 0.)
        self.assertFalse(edges.grad[batch.bridges[:, :, 0] < 0].any())


class BridgePolicyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.policy = BridgePolicy(hidden_dim=8, ffn_dim=16)
        self.batch = make_batch(("C1CC1", "N"), ("CC1CC1", "O"), ("CCCCC", "CCC"))
        self.graph = assemble_pair(self.batch)

    def test_only_bridges_are_cut_in_both_directions_with_one_budget(self):
        batch, full = self.batch, self.graph
        original = full.bonds.clone()
        self.assertEqual((batch.bridges[:, :, 0] >= 0).sum(1).tolist(), [0, 1, 6])
        with torch.no_grad():
            self.policy.stop[-1].weight.zero_()
            self.policy.stop[-1].bias.fill_(-2)
        path = self.policy(batch, full)
        self.assertEqual(path.removed.sum(1).tolist(), [0, 1, 4])
        self.assertEqual(path.log_prob[0].item(), 0.0)
        self.assertAlmostEqual(path.log_prob[1].item(), -math.log1p(math.exp(-2)), places=6)
        self.assertIs(path.graph.features, full.features)
        torch.testing.assert_close(full.bonds, original)
        for row, mask in enumerate(path.removed):
            expected = original[row].clone()
            for i, j in batch.bridges[row, mask].tolist():
                self.assertLess(i, j)
                self.assertEqual(expected[i, j].item(), 1.0)
                expected[i, j] = expected[j, i] = 0
            torch.testing.assert_close(path.graph.bonds[row], expected)
        # 甲基环丙烷切下一个末端原子后，三个环内键和四个自环均保留。
        self.assertEqual(path.graph.bonds[1, :4, :4].sum().item(), 10)
        path.log_prob.sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.policy.parameters()))

    def test_stop_threshold_and_empty_candidate_batch(self):
        with torch.no_grad():
            self.policy.stop[-1].weight.zero_()
            self.policy.stop[-1].bias.zero_()
        path = self.policy(self.batch, self.graph)
        self.assertFalse(path.removed.any())
        torch.testing.assert_close(path.log_prob, torch.tensor([0., -math.log(2), -math.log(2)]))
        batch = make_batch(("C1CC1", "N"), ("[Na+].[Cl-]", "O"))
        graph = assemble_pair(batch)
        self.assertEqual(batch.bridges.shape, (2, 0, 2))
        for sample in (True, False):
            path = self.policy(batch, graph, sample=sample)
            self.assertEqual(path.log_prob.tolist(), [0., 0.])
            torch.testing.assert_close(path.graph.bonds, graph.bonds)

    def test_edge_and_stop_inputs_match_separate_molecule_calculation(self):
        # 对照逐分子计算，检验均值分母、端点对称性、对侧信息和 t/T。
        a, b = molecule_graph("CCO"), molecule_graph("CN")
        batch = make_batch(("CCO", "CN"), ("CCCCCC", "O"))
        graph = assemble_pair(batch)
        removed = torch.zeros_like(batch.bridges[:, :, 0], dtype=torch.bool)
        removed[0, 0] = True
        graph = cut_bridges(graph, batch.bridges, removed)

        def encode(features, bonds):
            h = self.policy.atom_encoder(features)
            total = h
            for block in self.policy.blocks:
                h = block(h, bonds)
                total = total + h
            return total

        ha = encode(a.features, graph.bonds[0, :3, :3])
        hb = encode(b.features, b.bonds)
        ga, gb = ha.mean(0), hb.mean(0)
        stop, edges = self.policy.scores(batch, graph, 1)
        stop_ref = self.policy.stop(torch.cat((ga + gb, (ga - gb).abs(), torch.tensor([0.25]))))
        torch.testing.assert_close(stop[0], stop_ref[0])
        atoms = torch.cat((ha, hb))
        for k, (i, j) in enumerate(batch.bridges[0, :3].tolist()):
            other = gb if i < len(ha) else ga
            x = torch.cat((atoms[i] + atoms[j], (atoms[i] - atoms[j]).abs(), other))
            torch.testing.assert_close(edges[0, k], self.policy.edge(x)[0])
        flipped = batch._replace(bridges=batch.bridges.flip(-1))
        torch.testing.assert_close(self.policy.scores(flipped, graph, 1), (stop, edges))

    def test_sampled_path_probability_includes_stop_and_refreshes_graph(self):
        batch = make_batch(("CCC", "CO"))
        graph = assemble_pair(batch)
        stops = torch.tensor([-0.7, 0.2], requires_grad=True)
        edges = torch.tensor([[0., 1., 2.], [3., 2., 1.]], requires_grad=True)

        def scores(pairs, current, step):
            self.assertEqual((graph.bonds - current.bonds).sum().item(), 2 * step)
            return stops[step:step + 1], edges[step:step + 1]

        with patch.object(self.policy, "scores", side_effect=scores), \
                patch("torch.rand", side_effect=[torch.tensor([0.9]), torch.tensor([0.1])]):
            path = self.policy(batch, graph, sample=True)
        self.assertEqual(path.removed.sum().item(), 1)
        k = path.removed[0].nonzero().item()
        reference = ((1 - stops[0].sigmoid()) * edges[0].softmax(0)[k] * stops[1].sigmoid()).log()
        torch.testing.assert_close(path.log_prob[0], reference)
        torch.testing.assert_close(torch.autograd.grad(path.log_prob.sum(), (stops, edges)),
                                   torch.autograd.grad(reference, (stops, edges)))

    def test_random_counts_match_each_side_of_each_pair(self):
        edges = self.batch.bridges[:, :, 0]
        left = edges < self.batch.left_lengths[:, None]
        chosen = torch.zeros_like(left)
        chosen[1, 0] = True
        chosen[2, [0, 1, 4]] = True
        variants = set()
        for seed in range(10):
            random = matched_random_cuts(self.batch, chosen, torch.Generator().manual_seed(seed))
            self.assertFalse((random & (edges < 0)).any())
            for side in (left, ~left):
                torch.testing.assert_close((random & side).sum(1), (chosen & side).sum(1))
            variants.add(tuple(random[2].tolist()))
        self.assertGreater(len(variants), 1)

    def test_alternating_updates_match_per_pair_reward_and_freeze_other_network(self):
        model = MolBridge(3, hidden_dim=8, ffn_dim=16, num_layers=1, dropout=0.5,
                          use_learned_graph=False, pair_readout="concat")
        samples = [(molecule_graph(a), molecule_graph(b), y)
                   for a, b, y in [("CCCO", "N", 0), ("CN", "CC", 1), ("C", "O", 2)]]
        loader = DataLoader(samples, batch_size=3, collate_fn=collate_pairs)
        initial = deepcopy(model.state_dict())
        with torch.no_grad():
            self.policy.stop[-1].bias.fill_(-2)
        reference = deepcopy(self.policy)
        model.eval()
        torch.manual_seed(19)
        batch, labels = next(iter(loader))
        full = assemble_pair(batch)
        path = reference(batch, full, sample=True)
        with torch.no_grad():
            reward = (batch_loss(model(batch), labels, reduction="none")
                      - batch_loss(model(batch, path.graph), labels, reduction="none"))
        self.assertTrue(reward.abs().max() > 0)
        self.assertEqual(reward[2].item(), 0)
        expected = torch.optim.SGD(reference.parameters(), lr=0.2)
        (-reward * path.log_prob).mean().backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
        expected.step()

        torch.manual_seed(19)
        optimizer = torch.optim.SGD(self.policy.parameters(), lr=0.2)
        stats = train_policy_epoch(model.train(), self.policy, loader, optimizer, "cpu", clip_norm=1.)
        self.assertAlmostEqual(stats[0], reward.mean().item())
        self.assertAlmostEqual(stats[1], path.removed.sum().item() / 3)
        torch.testing.assert_close(self.policy.state_dict(), reference.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close(model.state_dict(), initial, atol=0, rtol=0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        train_epoch(model, loader, optimizer, "cpu", clip_norm=1., policy=self.policy)
        self.assertFalse(torch.equal(model.classifier[-1].weight, initial["classifier.4.weight"]))
        self.assertTrue(all(p.grad is None for p in self.policy.parameters()))
        torch.testing.assert_close(self.policy.state_dict(), reference.state_dict(), atol=0, rtol=0)

    def test_positive_scale_weights_complete_paths_before_batch_mean(self):
        """四个药对分别为多步正收益、负收益、直接 STOP、无桥。"""
        samples = [(molecule_graph(a), molecule_graph("N"), 0) for a in ("CCCC", "CC", "CC", "C")]
        loader = DataLoader(samples, batch_size=4, collate_fn=collate_pairs)
        batch, _ = next(iter(loader))
        removed = torch.tensor([[1, 1, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=torch.bool)
        graph = cut_bridges(assemble_pair(batch), batch.bridges, removed)
        model = MolBridge(3, hidden_dim=8, ffn_dim=16, use_learned_graph=False)
        before = torch.tensor([1., 1., 1., 1.])
        after = torch.tensor([0.5, 2.5, 1., 1.])
        for scale, expected in [(1., [0.5, -1.5, 0., 0.]), (2., [1., -1.5, 0., 0.])]:
            with self.subTest(scale=scale):
                log_prob = torch.tensor([-2., -1., -0.5, 0.], requires_grad=True)
                path = Rollout(graph, removed, log_prob)
                optimizer = torch.optim.SGD(self.policy.parameters(), lr=0.1)
                with patch.object(self.policy, "forward", return_value=path), \
                        patch("method.train.batch_loss", side_effect=[before, after]):
                    reward, cuts = train_policy_epoch(model, self.policy, loader, optimizer, "cpu",
                                                      clip_norm=1., positive_reward_scale=scale)
                self.assertEqual(reward, sum(expected) / 4)
                self.assertEqual(cuts, 3 / 4)
                torch.testing.assert_close(log_prob.grad, -torch.tensor(expected) / 4)
                self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_validation_without_bridges_has_no_stop_rate(self):
        loader = DataLoader([(molecule_graph("C1CC1"), molecule_graph("N"), 0)], collate_fn=collate_pairs)
        model = MolBridge(2, hidden_dim=8, ffn_dim=16, use_learned_graph=False)
        metrics, _, _ = evaluate(model, loader, "cpu", policy=self.policy)
        self.assertIsNone(metrics["immediate_stop_rate_if_eligible"])
