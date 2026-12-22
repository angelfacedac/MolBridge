"""OPT-004/7 的逐步收益、采样路径和策略梯度。"""

import unittest
from copy import deepcopy
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from method.data import collate_pairs, molecule_graph
from method.expected_reward import expected_reward_loss
from method.metrics import batch_loss
from method.model import MolBridge, assemble_pair
from method.policy import UnifiedBridgePolicy
from method.train import train_expected_reward_epoch


class ExpectedRewardTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = MolBridge(3, hidden_dim=8, ffn_dim=16, classifier_dim=8,
                               use_learned_graph=False, pair_readout="concat").eval()
        self.policy = UnifiedBridgePolicy(hidden_dim=8, ffn_dim=16)
        self.samples = [(molecule_graph(a), molecule_graph(b), y) for a, b, y in [
            ("CCC", "CO", 0), ("CN", "N", 1), ("C1CC1", "O", 2), ("CCCCC", "CCC", 1),
        ]]

    def test_immediate_stop_still_uses_every_action_gradient(self):
        batch, labels = collate_pairs(self.samples[:1])
        logits = torch.tensor([[1., 0., -1., 2.]], requires_grad=True)
        # 三个试删损失分别比当前低 0.25、高 0.5、低 0.125。STOP 本身奖励为零。
        rewards = torch.tensor([[0., 0.25, -0.5, 0.125]])
        before = torch.tensor([1.])
        with patch.object(self.policy, "scores", return_value=(logits[:, 0], logits[:, 1:])), \
                patch("method.expected_reward.batch_loss", return_value=before), \
                patch("method.expected_reward.action_losses", return_value=before - rewards), \
                patch("torch.multinomial", return_value=torch.tensor([[0]])) as draw:
            loss, reward, cuts, trials = expected_reward_loss(self.model, self.policy, batch, labels)
        self.assertEqual((reward.item(), cuts.item(), trials), (0., 0, 3))
        probs = logits.detach().softmax(1)
        torch.testing.assert_close(draw.call_args.args[0], probs)
        expected = (probs * rewards).sum()
        torch.testing.assert_close(loss, -expected)
        loss.backward()
        torch.testing.assert_close(logits.grad, probs * (expected - rewards))

    def reference_path(self, sample, actions, policy):
        """逐药对、逐动作独立改邻接矩阵，对照批量计算。动作编号 0 表示 STOP。"""
        batch, labels = collate_pairs([sample])
        graph = assemble_pair(batch)
        edges = dict(enumerate(batch.bridges[0].tolist(), start=1))
        initial = batch_loss(self.model(batch), labels).detach()
        before = initial
        total = initial.new_zeros(())
        for step, action in enumerate(actions):
            stop, scores = policy.scores(batch, graph, step)
            probs = torch.cat([stop, scores[0]])[[0, *edges]].softmax(0)
            graphs = {0: graph}
            losses = {0: before}
            with torch.no_grad():
                for key, (i, j) in edges.items():
                    bonds = graph.bonds.clone()
                    bonds[0, i, j] = bonds[0, j, i] = 0
                    graphs[key] = graph._replace(bonds=bonds)
                    losses[key] = batch_loss(self.model(batch, graphs[key]), labels)
            total = total - probs @ (before - torch.stack(list(losses.values())))
            if action == 0:
                break
            graph, before = graphs[action], losses[action]
            del edges[action]
        return total, initial - before

    def test_mixed_batch_matches_individual_trials_rewards_and_gradients(self):
        # 四行依次为切右侧后停止、无剩余桥、从一开始就无桥、达到 4 条上限。
        paths = [[3, 0], [1], [], [1, 2, 3, 4]]
        reference = deepcopy(self.policy)
        values = [self.reference_path(sample, actions, reference)
                  for sample, actions in zip(self.samples, paths)]
        expected = torch.stack([loss for loss, _ in values]).mean()
        expected.backward()
        batch, labels = collate_pairs(self.samples)
        draws = [torch.tensor([[3], [1], [0], [1]]),
                 *[torch.tensor([[0], [0], [0], [k]]) for k in (2, 3, 4)]]
        with patch("torch.multinomial", side_effect=draws) as draw:
            loss, rewards, cuts, trials = expected_reward_loss(self.model, self.policy, batch, labels)
        self.assertEqual(draw.call_count, 4)
        self.assertEqual(trials, 3 + 2 + 1 + 6 + 5 + 4 + 3)
        self.assertEqual(cuts.tolist(), [1, 1, 0, 4])
        for step, call in enumerate(draw.call_args_list):
            probs = call.args[0]
            self.assertFalse(probs[:, 1:][batch.bridges[:, :, 0] < 0].any())
            self.assertFalse(probs[3, 1:step + 1].any())
            if step >= 2:
                self.assertTrue((probs[:3, 0] == 1).all())
        torch.testing.assert_close(rewards, torch.stack([r for _, r in values]))
        torch.testing.assert_close(loss, expected)
        loss.backward()
        for actual, ref in zip(self.policy.parameters(), reference.parameters()):
            torch.testing.assert_close(actual.grad, ref.grad)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_optimizer_updates_only_policy_even_when_every_draw_stops(self):
        # 尾批无桥，不能触发额外的优化器步。
        loader = DataLoader(self.samples[:3], batch_size=2, collate_fn=collate_pairs)
        optimizer = torch.optim.SGD(self.policy.parameters(), lr=0.2)
        model_before = deepcopy(self.model.state_dict())
        policy_before = deepcopy(self.policy.state_dict())
        with patch("torch.multinomial", return_value=torch.zeros(2, 1, dtype=torch.long)), \
                patch.object(optimizer, "step", wraps=optimizer.step) as step:
            reward, cuts, expected, trials = train_expected_reward_epoch(
                self.model.train(), self.policy, loader, optimizer, "cpu", clip_norm=1.)
        self.assertEqual((reward, cuts, trials), (0., 0., 4))
        self.assertNotEqual(expected, 0.)
        step.assert_called_once()
        self.assertFalse(self.model.training)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        torch.testing.assert_close(self.model.state_dict(), model_before, rtol=0, atol=0)
        self.assertTrue(any(not torch.equal(p, policy_before[k]) for k, p in self.policy.named_parameters()))
