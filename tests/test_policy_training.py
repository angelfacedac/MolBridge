"""从预训练、交替更新、成对选模到独立重评。只读写临时目录。"""

import csv
import json
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import yaml

from method.cut_analysis import describe_cuts
from method.data import make_loader
from method.policy import BridgePolicy
from method.train import evaluate, evaluate_checkpoint, prepare_splits, train, train_policy_epoch


class PolicyTrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "data" / "Deng" / "0"
        self.folder.mkdir(parents=True)
        content = "smile_1,smile_2,label\nCCC,N,0\nCCC,CO,1\nC1CC1,O,2\n"
        for name in ("train", "val", "test"):
            (self.folder / f"{name}.csv").write_text(content)
        self.config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yml").read_text())
        self.default_policy = self.config["policy"]

        # /1 的归档配置没有 mode，沿用旧入口验证兼容性。
        self.config["policy"] = {
            "pretrain_epochs": 20, "lr": 0.001,
            "model": {"max_cuts": 4, "hidden_dim": 64, "ffn_dim": 256, "num_layers": 2},
        }

    def run_training(self):
        train(self.config, "Deng", [0], self.root / "data", self.root / "runs", "cpu")

    def test_invalid_sequential_settings(self):
        policy = self.config["policy"]
        for obj, key, value in [(policy, "pretrain_epochs", 200), (policy, "lr", 0.),
                                (policy["model"], "max_cuts", 0), (self.config["model"], "pair_readout", "sum"),
                                (self.config["model"], "use_learned_graph", True)]:
            with self.subTest(key=key), patch.dict(obj, {key: value}), self.assertRaises(ValueError):
                self.run_training()
        self.assertFalse((self.root / "runs").exists())

    def test_invalid_positive_scale(self):
        for scale in [0, -1, True, "2", float("inf"), float("nan")]:
            with self.subTest(scale=scale), patch.dict(self.config["policy"], positive_reward_scale=scale):
                with self.assertRaisesRegex(ValueError, "positive_reward_scale"):
                    self.run_training()
        self.assertFalse((self.root / "runs").exists())

    def test_doubled_reward_and_greedy_rates(self):
        cfg = self.config
        self.assertEqual(self.default_policy, {
            "mode": "sequential", "pretrain_epochs": 20, "lr": 0.002, "positive_reward_scale": 2.0,
            "model": {"max_cuts": 4, "hidden_dim": 64, "ffn_dim": 256, "num_layers": 2},
        })
        cfg["policy"] = self.default_policy
        cfg["training"].update(epochs=3, warmup_epochs=1, batch_size=2)
        cfg["policy"]["pretrain_epochs"] = 1
        cfg["model"].update(hidden_dim=8, ffn_dim=16, classifier_dim=8)
        cfg["policy"]["model"].update(hidden_dim=8, ffn_dim=16)
        original_scores = BridgePolicy.scores

        def scores(policy, batch, graph, step):
            # 三个药对分别直接停止、删三条、无桥。尾批只有一个药对。
            stop, edges = original_scores(policy, batch, graph, step)
            count = (batch.bridges[:, :, 0] >= 0).sum(1)
            return torch.where(count == 3, -100., 100.) + stop, edges

        with patch.object(BridgePolicy, "scores", scores), redirect_stdout(StringIO()), \
                patch("method.train.train_policy_epoch", wraps=train_policy_epoch) as updates:
            self.run_training()
        self.assertEqual([call.kwargs["positive_reward_scale"] for call in updates.call_args_list], [2., 2.])
        fold, = (self.root / "runs").glob("*/fold-0")
        resolved = yaml.safe_load((fold.parent / "config.yml").read_text())
        self.assertEqual(resolved["policy"], cfg["policy"])
        with (fold / "history.csv").open() as stream:
            pretrain, *joint = csv.DictReader(stream)
        self.assertEqual((pretrain["train_cut_rate"], pretrain["val_stop_rate"]), ("", ""))
        for row in joint:
            self.assertEqual(float(row["sample_cuts"]), 1.)
            self.assertEqual(float(row["train_cut_rate"]), 1 / 3)
            self.assertEqual(float(row["val_stop_rate"]), 1 / 2)
        report = json.loads((fold / "test_controls.json").read_text())
        self.assertEqual(report["diagnostics"]["immediate_stop_rate_if_eligible"], 1 / 2)
        self.assertEqual(len(report["random"]["repeats"]), 10)
        for row in [report["policy"], *report["random"]["repeats"]]:
            self.assertAlmostEqual(row["accuracy"] - report["full"]["accuracy"],
                                   (row["wrong_to_right"] - row["right_to_wrong"]) / 3)

    def test_diagnostics_exclude_forced_stop_and_use_local_indices(self):
        rows, cache = prepare_splits(self.root / "data", self.folder, ["test"], 65)
        dataset = make_loader(rows["test"], cache, self.config["training"]).dataset
        destination = self.root / "trace.jsonl"
        # 使用规范化后的原子编号，丙烷的中心原子不一定编号为 1。
        first_bridge = cache["CCC"].bridges[0].tolist()
        stats = describe_cuts(dataset, [[], [first_bridge, [3, 4]], []], destination)
        self.assertEqual(stats["pairs_with_bridges"], 2)
        self.assertEqual(stats["immediate_stop_rate_if_eligible"], 0.5)
        self.assertEqual(stats["drugs_with_different_cuts"], 1)
        self.assertEqual(stats["cuts_per_pair"], {0: 2, 2: 1})
        self.assertEqual(stats["component_sizes"], {1: 5, 2: 1, 3: 2})
        self.assertEqual(stats["singleton_fraction"], 5 / 8)
        trace = json.loads(destination.read_text().splitlines()[1])
        self.assertEqual(trace["right"]["cuts"], [[0, 1]])
        self.assertEqual(trace["right"]["component_sizes"], [1, 1])

    def test_selected_pair_of_weights_and_all_controls_replay(self):
        cfg = self.config
        cfg["training"].update(epochs=3, warmup_epochs=1, batch_size=2)
        cfg["model"].update(hidden_dim=8, ffn_dim=16, classifier_dim=8)
        cfg["policy"].update(pretrain_epochs=1)
        cfg["policy"]["model"].update(hidden_dim=8, ffn_dim=16)
        snapshots = []

        def validate(model, loader, device, *, policy, soft):
            self.assertFalse(soft)
            result = evaluate(model, loader, device, policy=policy)
            snapshots.append((deepcopy(model.state_dict()), deepcopy(policy.state_dict()) if policy else None))
            # 预训练成绩最高但没有策略。两次交替训练同分，应选择较早的一次。
            result[0]["macro_f1"] = 1.0 if policy is None else 0.7
            return result

        with patch("method.train.evaluate", side_effect=validate), redirect_stdout(StringIO()):
            self.run_training()
        fold, = (self.root / "runs").glob("*/fold-0")
        saved = torch.load(fold / "best.pt", weights_only=True)
        self.assertIsNone(snapshots[0][1])
        self.assertEqual(saved["epoch"], 2)
        torch.testing.assert_close(saved["weights"], snapshots[1][0], atol=0, rtol=0)
        torch.testing.assert_close(saved["policy_weights"], snapshots[1][1], atol=0, rtol=0)
        with (fold / "history.csv").open() as stream:
            history = list(csv.DictReader(stream))
        self.assertEqual([row["policy_lr"] for row in history], ["", "0.001", "0.001"])
        report = json.loads((fold / "test_controls.json").read_text())
        self.assertEqual(report["policy"], json.loads((fold / "metrics.json").read_text())["scores"]["test"])
        self.assertEqual(report["full"].keys(), report["policy"].keys())
        random = report["random"]
        self.assertEqual(len(random["repeats"]), 10)
        for key in report["policy"]:
            values = [row[key] for row in random["repeats"]]
            self.assertEqual(random["summary"][key], {"mean": mean(values), "std": stdev(values)})
        with redirect_stdout(StringIO()):
            evaluate_checkpoint(fold / "best.pt", self.root / "data", "cpu")
        replay, = fold.glob("eval-*")
        for name in ("test_cuts.jsonl", "test_controls.json", "test_predictions.csv", "metrics.json"):
            self.assertEqual((fold / name).read_bytes(), (replay / name).read_bytes())
