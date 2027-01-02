import csv
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
import yaml

import compare_q
import select_q
from method.patterns import full_q, rollout
from method.patterns.data import reward_split
from method.patterns.model import PatternReward
from method.patterns.selection import Candidates, Molecule, PatternPolicy
from method.stages import sha256


CONFIG = Path(select_q.__file__).with_name("q_full.yml")


class FullQTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        a, b = Molecule("CCOCC", "cpu"), Molecule("N", "cpu")
        self.pairs = [Candidates(a, b), Candidates(b, b), Candidates(a, a), Candidates(b, a)]
        self.policy = PatternPolicy()
        self.prior = torch.arange(1, 66, dtype=torch.float64).log().log_softmax(0)
        self.reward = PatternReward([8, 4], 0.).eval().requires_grad_(False)
        self.settings = yaml.safe_load(CONFIG.read_text())["training"]

    def test_each_reward_uses_its_row_label_and_is_cached_once(self):
        pair = self.pairs[2]
        rows = [SimpleNamespace(label=y) for y in (0, 42, 64)]
        task = SimpleNamespace(records=rows, candidates=lambda _: pair,
                               reward=self.reward, log_prior=self.prior)
        settings = dict(self.settings, batch_size=2, block_size=7)
        optimizer = torch.optim.Adam(self.policy.parameters(), lr=.0001)
        with patch.object(self.reward, "forward", wraps=self.reward.forward) as calls:
            trainer = full_q.FullQ(task, self.policy, optimizer, settings)
            self.assertEqual(sum(len(c.args[0]) for c in calls.call_args_list), pair.size * len(rows))
            self.assertLessEqual(max(len(c.args[0]) for c in calls.call_args_list), 7)
        for row, target in zip(rows, trainer.targets, strict=True):
            logp = self.reward(pair.fingerprints(torch.arange(pair.size))).double().log_softmax(1)
            expected = logp[:, row.label] - self.prior[row.label] - .05
            torch.testing.assert_close(target, expected.float())
            self.assertFalse(target.requires_grad)
        before = self.policy.score[-1].weight.detach().clone()
        with patch.object(self.reward, "forward", side_effect=AssertionError("不应重算奖励")):
            for epoch in (1, 2):
                stats = trainer.train_epoch(epoch)
                self.assertEqual(stats["updates"], 2)
                self.assertEqual(stats["candidates"], 3 * pair.size)
                self.assertTrue(math.isfinite(stats["train_huber"]))
        self.assertFalse(torch.equal(self.policy.score[-1].weight, before))
        self.assertTrue(all(p.grad is None for p in self.reward.parameters()))

    def check_gradients(self, device, block_size):
        # 逐药对显式拼接的朴素实现。候选数 4、1、16、4，块边界可落在药对内部。
        policy = self.policy.to(device)
        reference = deepcopy(policy)
        pairs = self.pairs
        if device != "cpu":
            a, b = Molecule("CCOCC", device), Molecule("N", device)
            pairs = [Candidates(a, b), Candidates(b, b), Candidates(a, a), Candidates(b, a)]
        targets = [torch.linspace(-2, 3, p.size, device=device) for p in pairs]
        loss, gain, used = full_q.accumulate(policy, pairs, targets, block_size)

        predictions = []
        losses = []
        expected_gain, n = 0., 0
        for pair, r in zip(pairs, targets, strict=True):
            h = reference.pattern(pair.fingerprints(torch.arange(pair.size, device=device)))
            state = reference.state(pair.state(rollout.empty(pair, h), h))
            q = reference.score(torch.cat((state.expand(len(h), -1), h), dim=1)).flatten()
            predictions.append(q.detach())
            losses.append(F.huber_loss(q, r))
            if q.max().item() > 0:
                n += 1
                expected_gain += r[q.argmax()].item()
        direct = torch.stack(losses).mean()
        direct.backward()
        torch.testing.assert_close(loss, direct.detach())
        self.assertEqual(used.item(), n)
        self.assertAlmostEqual(gain.item(), expected_gain, places=5)
        with torch.no_grad():
            chunks = [s for s, _ in full_q.score_blocks(policy, pairs, block_size)]
            self.assertLessEqual(max(map(len, chunks)), block_size)
            torch.testing.assert_close(torch.cat(chunks), torch.cat(predictions), atol=1e-6, rtol=1e-5)
        for p, ref in zip(policy.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(p.grad, ref.grad, atol=1e-6, rtol=1e-5)

    def test_unequal_candidate_counts_and_chunked_backward(self):
        for block in (1, 7, 25, 8192):
            with self.subTest(block=block):
                self.policy.zero_grad(set_to_none=True)
                self.check_gradients("cpu", block)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA 不可用")
    def test_cuda_chunked_backward(self):
        self.check_gradients("cuda", 7)

    def test_greedy_matches_single_dqn_and_stops_at_zero(self):
        for pair in self.pairs:
            expected = rollout.greedy_order(self.policy, pair, max_patterns=1)
            self.assertEqual(full_q.greedy_order(self.policy, pair, 3), expected)
        pair = self.pairs[2]
        with torch.no_grad():
            self.policy.score[-1].weight.zero_()
            for value, expected in [(-1., []), (0., []), (.1, [0])]:
                self.policy.score[-1].bias.fill_(value)
                self.assertEqual(full_q.greedy_order(self.policy, pair, 1), expected)
        # 即使 STOP 获胜，也给每条候选回归梯度，STOP 本身不参与。
        with torch.no_grad():
            self.policy.score[-1].bias.zero_()
        loss, gain, used = full_q.accumulate(self.policy, [pair], [torch.ones(pair.size)], 3)
        self.assertEqual((loss.item(), gain.item(), used.item()), (.5, 0., 0))
        self.assertAlmostEqual(self.policy.score[-1].bias.grad.item(), -1.)

    def test_reject_incompatible_settings(self):
        for changes in (dict(block_size=0), dict(block_size=True), dict(max_patterns=2),
                        dict(max_patterns=True), dict(samples=8), dict(target_sync=5)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                full_q.validate(dict(self.settings, **changes))
        for args in (["--samples", "8"], ["--replay-capacity", "10"], ["--split", "test"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                select_q.main(["--config", str(CONFIG), *args])


class FullQRunTests(unittest.TestCase):
    def test_paired_validation_groups_and_alignment(self):
        with tempfile.TemporaryDirectory() as folder:
            baseline, full = Path(folder) / "baseline", Path(folder) / "full"
            for root, algorithm in ((baseline, "double_dqn"), (full, "full_q")):
                root.mkdir()
                (root / "run.json").write_text(json.dumps(dict(status="completed", split="val",
                    max_patterns=1, trained_max_patterns=1, source={}, split_sha256="val")))
                (root / "config.yml").write_text(f"algorithm: {algorithm}\n")
            header = "smile_1,smile_2,label,prediction\n"
            (baseline / "predictions.csv").write_text(header + "C,N,0,1\nN,O,1,1\nO,C,2,0\n")
            (full / "predictions.csv").write_text(header + "C,N,0,0\nN,O,1,0\nO,C,2,2\n")
            items = [dict(smile_1=a, smile_2=b, candidate_count=n, prediction=y)
                     for a, b, n, y in [("C", "N", 8, 0), ("N", "O", 272, 0), ("O", "C", 273, 2)]]
            (full / "patterns.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items))
            stats = compare_q.compare(baseline, full)
            self.assertEqual(stats["all"]["delta_acc"], 1 / 3)
            self.assertEqual(stats["1-8"]["corrected"], 1)
            self.assertEqual(stats["9-272"]["regressed"], 1)
            self.assertEqual(stats[">272"]["corrected"], 1)
            (baseline / "predictions.csv").write_text(header + "N,C,0,1\n")
            with self.assertRaisesRegex(ValueError, "未对齐"):
                compare_q.compare(baseline, full)

    def test_cli_best_checkpoint_and_greedy_reevaluation(self):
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
            with patch("method.patterns.double_dqn.DoubleDQN", side_effect=AssertionError("无需回放")):
                select_q.main([*args, "--epochs", "2", "--block-size", "13", "--batch-size", "64"])
            output, = (root / "out").iterdir()
            with (output / "history.csv").open() as stream:
                history = list(csv.DictReader(stream))
            self.assertEqual([int(x["updates"]) for x in history], [6, 6])
            self.assertEqual([int(x["candidates"]) for x in history], [329, 329])
            best = torch.load(output / "best.pt", weights_only=True)
            self.assertEqual(best["config"], yaml.safe_load((output / "config.yml").read_text()))
            self.assertEqual(best["config"]["training"]["block_size"], 13)
            self.assertEqual(best["epoch"], 1 + max(range(2), key=lambda i: float(history[i]["val_accuracy"])))
            self.assertEqual(best["val"], json.loads((output / "metrics.json").read_text()))
            self.assertEqual(json.loads((output / "train_metrics.json").read_text())["pairs"], 326)
            self.assertEqual(json.loads((output / "run.json").read_text())["status"], "completed")
            records = [json.loads(x) for x in (output / "patterns.jsonl").read_text().splitlines()]
            self.assertTrue(all(len(x["patterns"]) <= 1 for x in records))
            self.assertEqual([x["candidate_count"] for x in records], [4, 1, 1])
            with patch.object(full_q, "rewards", side_effect=AssertionError("重评不生成监督目标")):
                select_q.main(["--config", str(output / "config.yml"), "--evaluate", str(output / "best.pt")])
            second, = [p for p in (root / "out").iterdir() if p != output]
            for name in ("predictions.csv", "patterns.jsonl", "metrics.json"):
                self.assertEqual((output / name).read_bytes(), (second / name).read_bytes())
