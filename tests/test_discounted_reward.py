"""OPT-004/9 的折扣收益、路径梯度以及同批两次更新。"""

import unittest
from copy import deepcopy
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from method.cut_analysis import PredictorCuts
from method.data import collate_pairs, molecule_graph
from method.discounted_reward import discounted_reward_loss
from method.metrics import batch_loss
from method.model import MolBridge, assemble_pair
from method.policy import UnifiedBridgePolicy
from method.train import train_alternating_epoch


def sample(a, b, label=0):
    return molecule_graph(a), molecule_graph(b), label


class DiscountedRewardTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = MolBridge(3, hidden_dim=8, ffn_dim=16, classifier_dim=8,
                               use_learned_graph=False, pair_readout="concat").eval()
        self.policy = UnifiedBridgePolicy(hidden_dim=8, ffn_dim=16)

    def test_later_gain_reverses_first_step_gradient(self):
        # 文档算例：删 A 使损失上升 0.1，删 B 后比完整图低 0.4，此时无桥。
        pairs, labels = collate_pairs([sample("CCC", "N")])
        logits = torch.zeros(2, 3, requires_grad=True)
        scores = [(row[:1], row[None, 1:]) for row in logits]
        with patch.object(self.policy, "scores", side_effect=scores), \
                patch("torch.multinomial", side_effect=[torch.tensor([[1]]), torch.tensor([[2]])]), \
                patch("method.discounted_reward.batch_loss", side_effect=torch.tensor([[1.], [1.1], [0.6]])):
            loss, reward, cuts, returns = discounted_reward_loss(self.model, self.policy, pairs, labels, 0.9)
        torch.testing.assert_close(returns, torch.tensor([0.26]))
        torch.testing.assert_close(reward, torch.tensor([0.4]))
        self.assertEqual(cuts.item(), 2)
        loss.backward()
        # 每步梯度为 G_t × (动作概率 − 所选动作的 one-hot)，第二步不得再选 A。
        torch.testing.assert_close(logits.grad, torch.tensor([
            [0.26 / 3, -2 * 0.26 / 3, 0.26 / 3], [0.2, 0., -0.2],
        ]))

    def reference(self, item, actions, policy):
        """逐药对手工改图，显式求折扣和，对照批量反向递推。"""
        pairs, labels = collate_pairs([item])
        graph = assemble_pair(pairs)
        edges = dict(enumerate(pairs.bridges[0].tolist(), start=1))
        initial = batch_loss(self.model(pairs), labels).detach()
        rewards, log_probs = [], []
        for t, action in enumerate(actions):
            stop, scores = policy.scores(pairs, graph, t)
            choices = [0, *edges]
            probs = torch.cat((stop, scores[0]))[choices].softmax(0)
            log_probs.append(probs[choices.index(action)].log())
            if action:
                i, j = edges.pop(action)
                bonds = graph.bonds.clone()
                bonds[0, i, j] = bonds[0, j, i] = 0
                graph = graph._replace(bonds=bonds)
            with torch.no_grad():
                rewards.append(initial - batch_loss(self.model(pairs, graph), labels))
        returns = [sum(0.9 ** k * r for k, r in enumerate(rewards[t:])) for t in range(len(actions))]
        loss = -sum(g * lp for g, lp in zip(returns, log_probs))
        return loss, rewards[-1], returns[0]

    def test_mixed_lengths_stop_exhaustion_and_cap_match_individual_gradients(self):
        samples = [sample("CCC", "CO"), sample("CN", "N", 1), sample("CO", "CN"),
                   sample("CCCCC", "CCC", 2), sample("C1CC1", "N")]
        # 右侧删边后 STOP、最后一条桥、首步 STOP、上限、无桥。
        paths = [[3, 0], [1], [0], [1, 2, 3, 4], []]
        reference = deepcopy(self.policy)
        values = [self.reference(item, path, reference) for item, path in zip(samples, paths) if path]
        expected = sum(v[0] for v in values) / len(samples)
        expected.backward()
        pairs, labels = collate_pairs(samples)
        draws = [torch.tensor([[path[t] if t < len(path) else 0] for path in paths]) for t in range(4)]
        with patch("torch.multinomial", side_effect=draws) as draw:
            loss, rewards, cuts, returns = discounted_reward_loss(self.model, self.policy, pairs, labels, 0.9)
        self.assertEqual(draw.call_count, 4)
        self.assertEqual(cuts.tolist(), [1, 1, 0, 4, 0])
        torch.testing.assert_close(rewards, torch.tensor([v[1] for v in values] + [0.]))
        torch.testing.assert_close(returns, torch.tensor([v[2] for v in values] + [0.]))
        torch.testing.assert_close(loss, expected)
        loss.backward()
        for actual, ref in zip(self.policy.parameters(), reference.parameters()):
            torch.testing.assert_close(actual.grad, ref.grad)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_stop_first_has_zero_reward_and_no_enumeration(self):
        pairs, labels = collate_pairs([sample("CCC", "CO")])
        with patch("torch.multinomial", return_value=torch.tensor([[0]])), \
                patch.object(self.model, "forward", wraps=self.model.forward) as forward:
            loss, reward, cuts, returns = discounted_reward_loss(self.model, self.policy, pairs, labels, 0.9)
        self.assertEqual(forward.call_count, 1)
        self.assertEqual((loss.item(), reward.item(), cuts.item(), returns.item()), (0., 0., 0, 0.))
        loss.backward()
        self.assertTrue(all(torch.count_nonzero(p.grad) == 0 for p in self.policy.parameters()))

    def test_each_batch_updates_predictor_then_scores_fresh_path_with_new_weights(self):
        samples = [sample("CCC", "CO"), sample("CCC", "CO", 1), sample("C1CC1", "N")]
        loader = DataLoader(samples, batch_size=1, collate_fn=collate_pairs)
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)
        policy_optimizer = torch.optim.SGD(self.policy.parameters(), lr=0.01)
        rng = torch.Generator().manual_seed(43)
        cuts = PredictorCuts("cpu", generator=rng)
        events = []
        before = deepcopy(self.model.state_dict())
        policy_before = deepcopy(self.policy.state_dict())
        full = assemble_pair(collate_pairs(samples[:1])[0])
        predictor_weights = []

        def record_input(model, args):
            if model.training:
                self.assertFalse(self.policy.training)
                self.assertTrue(torch.is_grad_enabled())
                self.assertTrue(all(p.grad is None for p in self.policy.parameters()))
                events.append("预测")
            else:
                self.assertTrue(self.policy.training)
                self.assertFalse(torch.is_grad_enabled())
                self.assertTrue(all(p.grad is None for p in model.parameters()))
                torch.testing.assert_close(model.state_dict(), predictor_weights[-1], rtol=0, atol=0)
                events.append("完整图评分" if torch.equal(args[1].bonds, full.bonds) else "切分图评分")

        def predictor_step(*args):
            events.append("更新预测器")
            predictor_weights.append(deepcopy(self.model.state_dict()))

        def draw(probs, count, *, generator):
            # 预测器取第一条桥，策略重新从完整图取第三条桥，下一步均主动 STOP。
            self.assertIs(generator, rng if not self.policy.training else None)
            index = 1 if generator is rng else 3
            return (probs[:, index:index + 1] > 0).long() * index

        self.model.register_forward_pre_hook(record_input)
        optimizer.register_step_post_hook(predictor_step)
        policy_optimizer.register_step_post_hook(lambda *args: events.append("更新策略"))
        with patch("torch.multinomial", side_effect=draw):
            _, _, count, _ = train_alternating_epoch(
                self.model, self.policy, loader, optimizer, policy_optimizer, "cpu",
                clip_norm=1., strategy={"discount": 0.9}, predictor_cuts=cuts,
            )
        self.assertEqual(events, ["预测", "更新预测器", "完整图评分", "切分图评分", "更新策略"] * 2
                         + ["预测", "更新预测器"])
        self.assertEqual((cuts.cut_pairs.item(), count), (2, 2 / 3))
        self.assertTrue(any(not torch.equal(predictor_weights[0][k], v) for k, v in before.items()))
        self.assertTrue(any(not torch.equal(p, policy_before[k]) for k, p in self.policy.named_parameters()))
