"""用逐药对、逐路径的直接计算核对 /13、/14 的并行采样、最终奖励和梯度。"""

import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from method.cut_analysis import PredictorCuts
from method.data import DrugPair, collate_pairs, molecule_graph
from method.isolated_reward import SideRewards, grouped_loader
from method.metrics import batch_loss
from method.model import MolBridge, assemble_pair
from method.policy import UnifiedBridgePolicy
from method.rloo import greedy_batch, joint_rewards, joint_rloo_batch, loo_advantage, rloo_batch, sample_paths
from method.train import rloo_epoch, train_alternating_epoch


class RlooTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.policy = UnifiedBridgePolicy(max_cuts=None, hidden_dim=8, ffn_dim=16)
        self.judges = [MolBridge(3, hidden_dim=8, ffn_dim=16, classifier_dim=8,
                                 use_learned_graph=False, pair_readout="concat").eval().requires_grad_(False)
                       for _ in range(2)]
        self.samples = [(molecule_graph(a), molecule_graph(b), i % 3) for i, (a, b) in enumerate(
            [("CCCCCC", "CO"), ("CC", "CO"), ("C1CC1", "O"), ("CC", "N")])]
        self.pairs, self.labels = collate_pairs(self.samples)
        self.groups = torch.tensor([[0, 1], [1, 1], [0, 1], [-1, 0]])
        # 0 表示 STOP。含同一切法的两种顺序、删完所有桥边、无桥、奖励屏蔽。
        self.paths = [
            [[0], [1, 6, 0], [6, 1, 0], [1, 2, 3, 4, 5, 6]],
            [[2, 0], [0], [1, 2], [1, 0]],
            [[], [], [], []],
            [[0], [1], [0], [1]],
        ]

    def draws(self):
        return [torch.tensor([[p[t]] for paths in self.paths for p in paths if t < len(p)])
                for t in range(6)]

    def reference_path(self, row, actions, *, joint_model=None):
        """逐条手动切掉双向边。/14 直接评分，/13 分别恢复对侧再评分。"""
        pair, target = collate_pairs([self.samples[row]])
        full = assemble_pair(pair)
        current = full
        mask = torch.zeros(pair.bridges.size(1), dtype=torch.bool)
        log_prob = torch.tensor(0.)
        for t, action in enumerate(actions):
            stop, edges = self.policy.scores(pair, current, t)
            logits = torch.cat((stop, edges[0].masked_fill(mask.clone(), -torch.inf)))
            log_prob = log_prob + logits.log_softmax(0)[action]
            if action:
                mask[action - 1] = True
                i, j = pair.bridges[0, action - 1]
                bonds = current.bonds.clone()
                bonds[0, i, j] = bonds[0, j, i] = 0
                current = full._replace(bonds=bonds)
        if joint_model is not None:
            with torch.no_grad():
                reward = batch_loss(joint_model(pair), target) - batch_loss(joint_model(pair, current), target)
            return log_prob, reward
        reward = torch.tensor(0.)
        for side, group in enumerate(self.groups[row].tolist()):
            if group == -1:
                continue
            judge = self.judges[group]
            split = int(pair.left_lengths[0])
            keep = slice(split, None) if side == 0 else slice(None, split)
            bonds = current.bonds.clone()
            bonds[:, keep] = full.bonds[:, keep]
            reward += batch_loss(judge(pair), target) - batch_loss(judge(pair, full._replace(bonds=bonds)), target)
        return log_prob, reward

    def test_batched_loss_and_gradients_match_individual_paths(self):
        with patch("torch.multinomial", side_effect=self.draws()) as draw:
            loss, stats = rloo_batch(self.policy, self.judges, self.pairs, self.labels, self.groups, 4)
            grads = torch.autograd.grad(loss, tuple(self.policy.parameters()))
        self.assertEqual(draw.call_count, 6)  # 每个时间步只抽一次，反向重算不再抽样。
        expected = []
        for row, paths in enumerate(self.paths):
            log_probs, rewards = zip(*(self.reference_path(row, actions) for actions in paths))
            for i in range(4):
                baseline = sum(rewards[:i] + rewards[i + 1:]) / 3
                expected.append(-log_probs[i] * (rewards[i] - baseline))
        reference = torch.stack(expected).mean()
        torch.testing.assert_close(loss, reference)
        torch.testing.assert_close(grads, torch.autograd.grad(reference, tuple(self.policy.parameters())),
                                   rtol=1e-4, atol=1e-6)
        self.assertTrue(any(g.abs().sum() > 0 for g in grads))
        self.assertTrue(all(p.grad is None for judge in self.judges for p in judge.parameters()))
        self.assertEqual(stats[3], 3 + 4 + 1 + 2)
        self.assertEqual(stats[5], 2)

    def test_duplicate_final_graphs_share_scores_but_keep_both_paths(self):
        full = assemble_pair(self.pairs)
        with patch("torch.multinomial", side_effect=self.draws()):
            masks, log_probs = sample_paths(self.policy, self.pairs, full, 4)
        self.assertEqual(masks.sum(2).tolist(), [[0, 2, 2, 6], [1, 0, 2, 1], [0] * 4, [0, 1, 0, 1]])
        self.assertEqual(log_probs[2].tolist(), [0.] * 4)
        torch.testing.assert_close(masks[0, 1], masks[0, 2])
        judge = self.judges[0]
        with patch.object(judge, "predict_graph", wraps=judge.predict_graph) as predict:
            score = SideRewards(self.judges, self.groups, self.pairs, full, self.labels)
            rewards = score.terminal(masks)
        self.assertEqual(predict.call_count, 2)  # 完整图一次，所有不同的最终图一次。
        self.assertEqual(len(predict.call_args.args[0].bonds), 2)
        self.assertEqual(rewards[0, 1], rewards[0, 2])
        self.assertEqual(rewards[0, 0], 0.)
        self.assertFalse(rewards[2:].any())
        self.assertFalse(rewards.requires_grad)

    def test_advantage_only_compares_the_same_pair(self):
        rewards = torch.tensor([[0., -1., -2.], [0., 1., 2.], [0.1, 0.1, 0.1]])
        expected = torch.tensor([[1.5, 0., -1.5], [-1.5, 0., 1.5], [0., 0., 0.]])
        torch.testing.assert_close(loo_advantage(rewards), expected, rtol=0, atol=0)
        torch.testing.assert_close(loo_advantage(torch.tensor([[2., 5.]])), torch.tensor([[-3., 3.]]))

    def test_joint_rewards_and_policy_gradients_match_both_sides_cut_together(self):
        model = self.judges[0].requires_grad_(True)
        with patch("torch.multinomial", side_effect=self.draws()), \
                patch("method.rloo.joint_rewards", wraps=joint_rewards) as score:
            loss, stats = joint_rloo_batch(model, self.policy, self.pairs, self.labels, 4)
        loss.backward()
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertEqual(score.call_count, 1)
        self.assertEqual(stats[3], 3 + 4 + 1 + 2)
        expected, gains = [], []
        for row, paths in enumerate(self.paths):
            probs, rewards = zip(*(self.reference_path(row, path, joint_model=model) for path in paths))
            gains.extend(rewards)
            for i in range(4):
                other = sum(rewards[:i] + rewards[i + 1:]) / 3
                expected.append(-(rewards[i] - other) * probs[i])
        reference = torch.stack(expected).mean()
        torch.testing.assert_close(stats[0], torch.stack(gains).sum() / 4)
        torch.testing.assert_close(loss, reference)
        params = tuple(self.policy.parameters())
        torch.testing.assert_close([p.grad for p in params], list(torch.autograd.grad(reference, params)),
                                   rtol=1e-4, atol=1e-6)
        self.assertTrue(any(p.grad.abs().sum() for p in params))

    def test_alternating_predictor_then_fresh_joint_paths_and_no_bridge_batch(self):
        model = self.judges[0].requires_grad_(True)
        # 第一批左右各有一条桥。第二批无桥，只训练预测器。
        loader = DataLoader(self.samples[1:3], batch_size=1, collate_fn=collate_pairs)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        policy_optimizer = torch.optim.SGD(self.policy.parameters(), lr=0.01)
        rng = torch.Generator().manual_seed(43)
        cuts = PredictorCuts("cpu", generator=rng)
        events = []
        original = model.predict_graph

        def predict(graph, split):
            if model.training:
                self.assertFalse(self.policy.training)
                self.assertTrue(torch.is_grad_enabled())
                self.assertTrue(all(p.grad is None for p in self.policy.parameters()))
                events.append("预测")
            else:
                self.assertTrue(self.policy.training)
                self.assertFalse(torch.is_grad_enabled())
                self.assertTrue(all(p.grad is None for p in model.parameters()))
                events.append("评分")
            return original(graph, split)

        optimizer.register_step_post_hook(lambda *args: events.append("更新预测器"))
        policy_optimizer.register_step_post_hook(lambda *args: events.append("更新策略"))
        # 训练预测器只切左边。训练策略重新采两条路径，一条立即 STOP，一条切掉两侧。
        draws = [torch.tensor([[1]]), torch.tensor([[0]]), torch.tensor([[0], [2]]), torch.tensor([[1]])]
        with patch("torch.multinomial", side_effect=draws) as draw, \
                patch.object(model, "predict_graph", side_effect=predict) as calls:
            _, _, count, rate, unique, *_ = train_alternating_epoch(
                model, self.policy, loader, optimizer, policy_optimizer, "cpu", clip_norm=1.,
                strategy={"estimator": "rloo", "rloo_k": 2}, predictor_cuts=cuts,
            )
        self.assertEqual(events, ["预测", "更新预测器", "评分", "评分", "更新策略", "预测", "更新预测器"])
        self.assertEqual([c.kwargs.get("generator") for c in draw.call_args_list], [rng, rng, None, None])
        graphs = [c.args[0].bonds[0] for c in calls.call_args_list[:3]]
        self.assertEqual([(g[0, 1].item(), g[2, 3].item()) for g in graphs], [(0, 1), (1, 1), (0, 0)])
        self.assertEqual((cuts.cut_pairs.item(), count, rate, unique), (1, 0.5, 0.25, 1.5))

    def test_k16_single_pair_and_equal_reward_gradients(self):
        pair, label = collate_pairs(self.samples[:1])
        with torch.no_grad():
            self.policy.stop[-1].bias.fill_(-1000)
        loss, stats = rloo_batch(self.policy, self.judges, pair, label, self.groups[:1], 16)
        self.assertEqual(stats[1:].tolist(), [6., 1., 1., 0., 0.])
        loss.backward()
        self.assertTrue(all(p.grad is None or not p.grad.any() for p in self.policy.parameters()))

    def test_greedy_scores_once_and_excludes_forced_stops(self):
        with torch.no_grad():
            self.policy.stop[-1].bias.fill_(1000)
        with patch("torch.multinomial", side_effect=AssertionError("验证不采样")):
            stats = greedy_batch(self.policy, self.judges, self.pairs, self.labels, self.groups)
        self.assertEqual(stats.tolist(), [0., 0., 0., 3., 3.])

    def test_no_bridge_batch(self):
        cache = {s: molecule_graph(s).to_edges() for s in ("C1CC1", "O")}
        loader = grouped_loader([DrugPair("C1CC1", "O", 2)], cache, dict(batch_size=1, num_workers=0), [(0, 1)])
        with patch("method.train.update_weights", side_effect=AssertionError("无动作不更新")):
            train = rloo_epoch(self.policy, self.judges, loader, "cpu", {"rloo_k": 16}, 1., object())
            val = rloo_epoch(self.policy, self.judges, loader, "cpu", {}, 1.)
        self.assertEqual(train, [0., 0., 0., 1., 0., 0.])
        self.assertEqual(val, [0., 0., 0., None])
