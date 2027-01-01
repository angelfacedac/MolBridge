import csv
import io
import json
import math
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml

import select_q
from method.patterns import double_dqn as dqn
from method.patterns import rollout
from method.patterns.data import reward_split
from method.patterns.model import PatternReward
from method.patterns.selection import Candidates, Molecule, PatternPolicy
from method.patterns.selection_training import run, write_prefix_metrics
from method.stages import sha256


CONFIG = Path(select_q.__file__).with_name("q_selection.yml")


class DoubleDQNTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        mol = Molecule("CCOCC", "cpu")
        self.pair = Candidates(mol, Molecule("N", "cpu"))
        self.large = Candidates(mol, mol)
        self.online = PatternPolicy()
        self.reward = PatternReward([8, 4], 0.).eval().requires_grad_(False)
        self.prior = torch.arange(1, 66, dtype=torch.float64).log()
        self.prior -= self.prior.logsumexp(0)
        self.settings = yaml.safe_load(CONFIG.read_text())["training"]
        self.replay = dqn.Replay(100, 42)

    def episode(self, pair, epsilon=0.):
        return dqn.collect(self.online, self.reward, pair, self.prior, 0, 1, epsilon,
                           self.settings, random.Random(42), self.replay)

    def constant_q(self, value):
        with torch.no_grad():
            self.online.score[-1].weight.zero_()
            self.online.score[-1].bias.fill_(value)

    def test_first_stop_collects_eight_alternatives_from_empty_state(self):
        self.constant_q(0.)
        self.assertEqual(self.episode(self.large), (0, 0, 8))
        trials = self.replay.items
        self.assertEqual(len({t.action for t in trials}), 8)
        for t in trials:
            self.assertEqual(t.before, ())
            self.assertEqual(t.after, (t.action,))
            fp = self.large.fingerprints(torch.tensor([t.action]))
            expected = self.reward(fp).double().log_softmax(1)[0, 1] - self.prior[1] - .05
            self.assertAlmostEqual(t.reward, expected.item(), places=6)

    def test_main_advances_once_branches_share_prefix_and_rewards_telescope(self):
        self.constant_q(.2)
        gain, length, added = self.episode(self.pair)
        self.assertEqual((length, added), (4, 4 + 3 + 2 + 1))
        evidence = self.reward(self.pair.fingerprints(torch.arange(4))).double().log_softmax(1) - self.prior

        def value(ids):
            return (self.prior + evidence[list(ids)].sum(0)).log_softmax(0)[1].item()

        self.assertAlmostEqual(gain, value(range(4)) - value([]) - 4 * .05, places=6)
        for depth in range(4):
            step = [t for t in self.replay.items if t.depth == depth]
            self.assertEqual(step[0].action, depth)
            self.assertEqual({t.action for t in step}, set(range(depth, 4)))
            for t in step:
                self.assertEqual(t.before, tuple(range(depth)))
                self.assertAlmostEqual(t.reward, value(t.after) - value(t.before) - .05, places=6)

    def test_epsilon_random_action_and_inclusion_of_greedy_choice(self):
        values = torch.tensor([0., -1., 1., -2., -3.])
        rng = random.Random(456)
        for _ in range(20):
            action, trials = dqn.choose_trials(values, list(range(4)), 0., 2, rng)
            self.assertEqual((action, trials[0], len(set(trials))), (1, 1, 2))
        self.constant_q(-1.)
        self.assertEqual(self.episode(self.pair, epsilon=1.)[1], 4)
        self.settings["epochs"] = 3
        for epoch, expected in enumerate((.20, .125, .05), 1):
            self.assertAlmostEqual(dqn.epsilon_for_epoch(self.settings, epoch), expected)
        self.settings["epochs"] = 1
        self.assertEqual(dqn.epsilon_for_epoch(self.settings, 1), .2)

    def test_three_selections_still_try_eight_actions_per_state(self):
        self.settings["max_patterns"] = 3
        self.constant_q(1.)
        for epsilon in (0., 1.):
            with self.subTest(epsilon=epsilon):
                self.replay = dqn.Replay(100, 42)
                gain, length, added = self.episode(self.large, epsilon=epsilon)
                self.assertEqual((length, added), (3, 24))
                order = self.replay.items[0].history
                self.assertEqual(len(set(order)), 3)
                _, scores = rollout.selected_scores(self.large, self.reward, self.prior, order)
                expected = scores.log_softmax(0)[1] - self.prior[1] - 3 * .05
                self.assertAlmostEqual(gain, expected.item(), places=6)
                for depth in range(3):
                    trials = [t for t in self.replay.items if t.depth == depth]
                    self.assertEqual(len({t.action for t in trials}), 8)
                    self.assertEqual(trials[0].after, order[:depth + 1])
                    self.assertTrue(all(t.action not in t.before for t in trials))

    def test_terminal_counterfactual_has_no_future_value(self):
        self.constant_q(2.)
        target = deepcopy(self.online)
        # 同一药对混合不同深度。主路径在第二条后 STOP，试选的第三条仍有即时奖励。
        batch = [dqn.Transition(0, (0, 1), 1, 2, .25),
                 dqn.Transition(0, (0, 1), 2, 3, -.5),
                 dqn.Transition(0, (0, 1), 2, 2, .75)]
        capped = dqn.targets(self.online, target, [self.pair] * 3, batch, max_patterns=3)
        torch.testing.assert_close(capped, torch.tensor([2.25, -.5, .75]))
        uncapped = dqn.targets(self.online, target, [self.pair] * 3, batch)
        torch.testing.assert_close(uncapped, torch.tensor([2.25, 1.5, 2.75]))
        with patch.object(self.online, "encode", side_effect=AssertionError("已终止")):
            final = dqn.targets(self.online, target, [self.pair] * 2, batch[1:], max_patterns=3)
        torch.testing.assert_close(final, torch.tensor([-.5, .75]))

    def test_one_step_optimizer_uses_only_immediate_reward_at_cap(self):
        self.constant_q(1.)
        task = SimpleNamespace(records=[0], candidates=lambda _: self.pair)
        self.settings.update(batch_size=1, max_patterns=3)
        optimizer = torch.optim.Adam(self.online.parameters(), lr=.0001)
        trainer = dqn.DoubleDQN(task, self.online, optimizer, self.settings)
        trainer.replay.add(dqn.Transition(0, (0, 1), 2, 3, -.5))
        # Q=1, Y=-0.5，Huber(1.5)=1。若错误计入未来收益，Y 将变为 0.5。
        self.assertAlmostEqual(trainer.update(), 1.)
        self.assertLess(self.online.score[-1].bias.item(), 1.)
        self.assertTrue(all(p.grad is None for p in trainer.target.parameters()))

    def test_greedy_limits_and_prefixes_match_independent_predictions(self):
        self.constant_q(1.)
        order, _, scores = rollout.predict(self.online, self.reward, self.pair, self.prior)
        self.assertEqual(len(order), 4)
        prefixes, full = rollout.prefix_scores(self.pair, self.reward, self.prior, order)
        torch.testing.assert_close(full, scores)
        for k in (1, 2, 3):
            cut, _, scores = rollout.predict(self.online, self.reward, self.pair, self.prior,
                                             max_patterns=k)
            self.assertEqual(cut, order[:k])
            self.assertEqual(prefixes[k-1], scores.argmax().item())
            logp = self.reward(self.pair.fingerprints(torch.tensor(cut))).double().log_softmax(1)
            torch.testing.assert_close(scores, logp.sum(0) - (k - 1) * self.prior)
        self.settings["max_patterns"] = 3
        small = Candidates(Molecule("C", "cpu"), Molecule("N", "cpu"))
        self.assertEqual(self.episode(small)[1:], (1, 1))
        self.constant_q(0.)
        self.assertEqual(self.episode(self.large), (0, 0, 8))
        order, initial, scores = rollout.predict(self.online, self.reward, self.pair, self.prior,
                                                max_patterns=3)
        self.assertEqual((order, initial), ([], None))
        torch.testing.assert_close(scores, self.prior)

    def test_prefix_report_keeps_early_stop_and_counts_both_changes(self):
        choices = [([], []), ([0], [0]), ([0, 1, 2, 3], [1, 1, 0]), ([3, 2, 1, 0], [1, 0, 1])]
        with tempfile.TemporaryDirectory() as folder:
            write_prefix_metrics(Path(folder), torch.tensor([0, 1, 1, 1]), [0, 0, 1, 0], choices)
            report = json.loads((Path(folder) / "prefix_metrics.json").read_text())
        self.assertEqual([row["accuracy"] for row in report.values()], [.75, .5, .5])
        self.assertEqual(report["3"]["mean_count"], 1.75)
        self.assertEqual(report["3"]["corrected_by_full"], 1)
        self.assertEqual(report["3"]["regressed_by_full"], 1)

    def test_compact_replay_matches_dense_action_values_and_gradients(self):
        pairs = [self.pair, self.large, self.pair]
        prefixes = [(), (0, 5), (2,)]
        actions = [1, 12, 0]
        reference = deepcopy(self.online)
        compact = dqn.action_values(self.online, pairs, prefixes, actions)
        direct = []
        for pair, prefix, action in zip(pairs, prefixes, actions):
            h = reference.encode(pair)
            mask = dqn.state_mask(pair, [prefix])
            direct.append(reference(pair, h, mask)[0, 1 + action])
        dense = torch.stack(direct)
        chunked = dqn.action_values(self.online, pairs, prefixes, actions, block_size=1)
        torch.testing.assert_close(chunked, dense)
        torch.testing.assert_close(compact, dense)
        ((compact.sum() + chunked.sum()) / 2).backward()
        dense.sum().backward()
        for a, b in zip(self.online.parameters(), reference.parameters()):
            torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-5)

    def test_next_action_uses_all_candidates_target_value_can_be_negative(self):
        target = deepcopy(self.online)
        # 在线网络会选模式 3，即使它不在当前的试选动作中。
        # 目标网络对 3 的估值为负，也不能改成选自身最喜欢的动作或截成 0。
        batch = [dqn.Transition(0, (1, 0), 1, 2, -.155), dqn.Transition(0, (), 0, 3, .4),
                 dqn.Transition(0, (0, 1, 2), 3, 3, .7)]

        def online_scores(pair, h, selected):
            self.assertEqual(selected.tolist(), [[0, 1, 1, 0], [0, 0, 0, 1]])
            return torch.tensor([[0., 1., -math.inf, -math.inf, 2.],
                                 [0., -1., -2., 0., -math.inf]])

        with patch.object(self.online, 'forward', side_effect=online_scores), \
                patch.object(dqn, "action_values", return_value=torch.tensor([-.25])) as estimate:
            actual = dqn.targets(self.online, target, [self.pair] * 3, batch)
        estimate.assert_called_once_with(target, [self.pair], [(1, 2)], (3,))
        torch.testing.assert_close(actual, torch.tensor([-.405, .4, .7]))
        self.assertFalse(actual.requires_grad)

    def test_replay_eviction_and_target_sync_by_optimizer_step(self):
        task = SimpleNamespace(records=[0], candidates=lambda _: self.pair)
        self.settings.update(batch_size=2, replay_capacity=2, target_sync=2)
        self.constant_q(1.)
        optimizer = torch.optim.Adam(self.online.parameters(), lr=.0001)
        trainer = dqn.DoubleDQN(task, self.online, optimizer, self.settings)
        for i in range(3):
            trainer.replay.add(dqn.Transition(0, (), 0, i, 2.))
        self.assertEqual({t.action for t in trainer.replay.sample(2)}, {1, 2})
        self.assertFalse(trainer.target.training)
        initial = self.online.score[-1].bias.detach().clone()
        # Q=1, Y=2+1, Huber(2)=1.5
        self.assertAlmostEqual(trainer.update(), 1.5)
        self.assertFalse(torch.equal(initial, self.online.score[-1].bias))
        torch.testing.assert_close(initial, trainer.target.score[-1].bias)
        self.assertTrue(math.isfinite(trainer.update()))
        for online, frozen in zip(self.online.parameters(), trainer.target.parameters()):
            torch.testing.assert_close(online, frozen)
            self.assertIsNone(frozen.grad)
            self.assertFalse(frozen.requires_grad)

    def test_invalid_settings(self):
        for changes in (dict(epsilon_start=1.1), dict(epsilon_end=-1), dict(epsilon_end=.5),
                        dict(target_sync=0), dict(update_every=-1), dict(samples=None),
                        dict(replay_capacity=63), dict(max_patterns=0), dict(max_patterns=-1),
                        dict(max_patterns=2.5), dict(max_patterns=True)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                dqn.validate(dict(self.settings, **changes))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA 不可用")
    def test_cuda_loss_matches_cpu(self):
        target = deepcopy(self.online)
        task = SimpleNamespace(records=[0], candidates=lambda _: self.pair)
        batch = [dqn.Transition(0, (1,), 1, 3, .2), dqn.Transition(0, (), 0, 0, .5)]
        cpu = dqn.td_loss(self.online, target, task, batch)
        pair = Candidates(Molecule("CCOCC", "cuda"), Molecule("N", "cuda"))
        task.candidates = lambda _: pair
        gpu = dqn.td_loss(self.online.cuda(), target.cuda(), task, batch)
        torch.testing.assert_close(gpu.cpu(), cpu)


class DoubleDQNRunTests(unittest.TestCase):
    def test_cli_training_best_reload_and_separate_test(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            data = root / "Deng" / "0"
            data.mkdir(parents=True)
            header = "smile_1,smile_2,label\n"
            rows = [f"{'C' * (i // 25 + 1)}O,{'C' * (i % 25 + 1)}N,{i % 65}\n" for i in range(325)]
            (data / "train.csv").write_text(header + "".join(rows) + "CCOCC,N,0\n")
            (data / "val.csv").write_text(header + "CCOCC,C,0\nCO,C,1\nCC,Cl,2\n")
            _, _, _, source = reward_split(root)
            params = {"hidden_dims": [8, 4], "dropout": 0.0}
            weight = root / "reward.pt"
            torch.save({"model": PatternReward(**params).state_dict(), "epoch": 6,
                        "source": source, "config": {"model": params}}, weight)
            config = yaml.safe_load(CONFIG.read_text())
            config.update(device="cpu", data_root=folder, output_root="out",
                          reward_checkpoint=weight.name, reward_sha256=sha256(weight))
            cfg = root / "config.yml"
            cfg.write_text(yaml.safe_dump(config))
            args = ["--config", str(cfg)]
            select_q.main([*args, "--lr", ".0001", "--epochs", "2", "--samples", "3",
                           "--batch-size", "8", "--replay-capacity", "32",
                           "--update-every", "64", "--target-sync", "2"])
            output, = (root / "out").iterdir()
            with (output / "history.csv").open() as stream:
                history = list(csv.DictReader(stream))
            self.assertEqual(len(history), 2)
            self.assertEqual([int(row["total_updates"]) for row in history], [6, 12])
            self.assertEqual([int(row["replay_size"]) for row in history], [32, 32])
            self.assertTrue(all(math.isfinite(float(row["td_loss"])) for row in history))
            self.assertEqual(len(list(output.glob("*.pt"))), 1)
            checkpoint = output / "best.pt"
            best = torch.load(checkpoint, weights_only=True)
            self.assertEqual(best["epoch"], 1 + max(range(2), key=lambda i: float(history[i]["val_accuracy"])))
            self.assertEqual(best["config"]["training"]["update_every"], 64)
            self.assertEqual(best["config"]["training"]["target_sync"], 2)
            self.assertEqual(best["source"]["policy_train"], 326)
            self.assertEqual(best["val"], json.loads((output / "metrics.json").read_text()))
            self.assertEqual(best["config"], yaml.safe_load((output / "config.yml").read_text()))
            (data / "test.csv").write_bytes((data / "val.csv").read_bytes())
            select_q.main([*args, "--evaluate", str(checkpoint), "--split", "test"])
            replay, = [p for p in (root / "out").iterdir() if p != output]
            for filename in ("metrics.json", "patterns.jsonl", "predictions.csv", "prefix_metrics.json"):
                self.assertEqual((output / filename).read_bytes(), (replay / filename).read_bytes())
            with self.assertRaisesRegex(ValueError, "不能跨选择算法"):
                run(dict(best["config"], algorithm="policy_gradient"), root, evaluate=checkpoint)

            # 用同一份微型数据检查 /3 的逐轮验证、选模和权重重评。
            capped_root = root / "capped"
            select_q.main([*args, "--output-root", str(capped_root), "--lr", ".0001",
                           "--epochs", "1", "--max-patterns", "3", "--update-every", "64"])
            capped, = capped_root.iterdir()
            state = torch.load(capped / "best.pt", weights_only=True)
            self.assertEqual(state["config"]["training"]["max_patterns"], 3)
            self.assertEqual(state["val"]["four_plus_rate"], 0.)
            self.assertEqual(state["val"], json.loads((capped / "metrics.json").read_text()))
            select_q.main([*args, "--output-root", str(capped_root), "--evaluate", str(capped / "best.pt")])
            loaded, = (p for p in capped_root.iterdir() if p != capped)
            self.assertEqual(yaml.safe_load((loaded / "config.yml").read_text())["training"]["max_patterns"], 3)
            self.assertEqual((capped / "patterns.jsonl").read_bytes(), (loaded / "patterns.jsonl").read_bytes())
            with self.assertRaisesRegex(ValueError, "max_patterns"):
                run(dict(config, training={"max_patterns": 4}), root, evaluate=capped / "best.pt")

            # 构造不含上限字段的 /2 权重，令所有合法动作 Q=1，避免随机初始化提前停止。
            best["config"]["training"].pop("max_patterns", None)
            best["model"]["score.2.weight"].zero_()
            best["model"]["score.2.bias"].fill_(1.)
            old = root / "old.pt"
            torch.save(best, old)
            for k in (None, 3):
                out = root / f"old-{k}"
                extra = [] if k is None else ["--max-patterns", str(k)]
                select_q.main([*args, "--evaluate", str(old), "--output-root", str(out), *extra])
                folder, = out.iterdir()
                meta = json.loads((folder / "run.json").read_text())
                self.assertIsNone(meta["trained_max_patterns"])
                self.assertEqual(meta["max_patterns"], k)
                row = json.loads((folder / "patterns.jsonl").read_text().splitlines()[0])
                self.assertEqual(len(row["patterns"]), k or 4)
                if k is None:
                    expected = row["prefix_predictions"][2]
                else:
                    self.assertEqual(row["prediction"], expected)
