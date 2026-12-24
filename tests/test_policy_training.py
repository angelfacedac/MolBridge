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

from main import main
from method.cut_analysis import compare_cuts, describe_cuts
from method.data import make_loader
from method.policy import BridgePolicy, UnifiedBridgePolicy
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
        # /9 的训练协议作为历史回归用例，不随 /10 的默认训练方式一起改变。
        self.default_policy = self.config["policy"].copy()
        for key in ("reward_groups", "estimator", "rloo_k"):
            self.default_policy.pop(key)
        self.default_policy.update(objective="discounted_reinforce", sample_for_predictor=True)

        # /1 的归档配置没有 mode，沿用旧入口验证兼容性。
        self.config["policy"] = {
            "pretrain_epochs": 20, "lr": 0.001,
            "model": {"max_cuts": 4, "hidden_dim": 64, "ffn_dim": 256, "num_layers": 2},
        }

    def run_training(self):
        train(self.config, "Deng", [0], self.root / "data", self.root / "runs", "cpu")

    def use_tiny_config(self):
        cfg = self.config
        cfg["training"].update(epochs=3, warmup_epochs=1, batch_size=2)
        cfg["model"].update(hidden_dim=8, ffn_dim=16, classifier_dim=8)
        if cfg["policy"]["pretrain_epochs"]:
            cfg["policy"]["pretrain_epochs"] = 1
        cfg["policy"]["model"].update(hidden_dim=8, ffn_dim=16)

    def test_invalid_sequential_settings(self):
        policy = self.config["policy"]
        for obj, key, value in [(policy, "pretrain_epochs", 200), (policy, "lr", 0.),
                                (policy["model"], "max_cuts", 0), (policy["model"], "max_cuts", None),
                                (self.config["model"], "pair_readout", "sum"),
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

    def test_unified_policy_defaults_and_unscaled_reward(self):
        self.assertEqual(self.default_policy, {
            "mode": "unified_softmax", "pretrain_epochs": 0, "lr": 0.002, "positive_reward_scale": 1.0,
            "sample_for_predictor": True, "objective": "discounted_reinforce", "discount": 0.9,
            "model": {"max_cuts": 4, "hidden_dim": 64, "ffn_dim": 256, "num_layers": 2},
        })
        self.config["policy"] = self.default_policy
        with patch.dict(self.default_policy, positive_reward_scale=2.), self.assertRaisesRegex(
                ValueError, "positive_reward_scale"):
            self.run_training()
        # /5 归档配置没有这两个字段，第一遍使用 REINFORCE，第二遍仍贪心。
        self.use_archived_policy("reinforce")
        self.config["policy"].pop("sample_for_predictor")
        self.check_greedy_rates(1.)

    def use_archived_policy(self, objective):
        policy = self.default_policy
        policy.pop("discount")
        policy["pretrain_epochs"] = 20
        if objective == "reinforce":
            policy.pop("objective")
        else:
            policy["objective"] = objective
        self.config["policy"] = policy

    def test_invalid_objective_settings(self):
        self.config["policy"] = self.default_policy
        for settings in [{"objective": "unknown"}, {"sample_for_predictor": False},
                         {"objective": "expected_immediate_reward", "sample_for_predictor": False},
                         {"mode": "sequential", "sample_for_predictor": False}]:
            with self.subTest(settings=settings), patch.dict(self.default_policy, settings), \
                    self.assertRaisesRegex(ValueError, "objective|expected_immediate_reward"):
                self.run_training()
        self.assertFalse((self.root / "runs").exists())

    def test_invalid_discount_before_creating_run(self):
        self.config["policy"] = self.default_policy
        for discount in (-0.1, 1.1, float("nan"), "0.9", None, True):
            with self.subTest(discount=discount), patch.dict(self.default_policy, discount=discount), \
                    self.assertRaisesRegex(ValueError, "discount"):
                self.run_training()
        self.assertFalse((self.root / "runs").exists())

    def test_invalid_predictor_sampling_settings(self):
        for mode, value in [("unified_softmax", "false"), ("sequential", True), ("soft_then_hard", True)]:
            with self.subTest(mode=mode, value=value), \
                    patch.dict(self.default_policy, mode=mode, sample_for_predictor=value), \
                    self.assertRaisesRegex(ValueError, "sample_for_predictor"):
                self.config["policy"] = self.default_policy
                self.run_training()
        self.assertFalse((self.root / "runs").exists())

    def test_two_independent_passes_then_greedy_validation_and_test(self):
        self.use_archived_policy("reinforce")
        self.use_tiny_config()
        self.config["training"].update(batch_size=3, epochs=2, warmup_epochs=0)
        original = UnifiedBridgePolicy.forward
        calls = []

        def observe(policy, batch, graph, *, sample=False, generator=None):
            calls.append((policy.training, torch.is_grad_enabled(), sample))
            if generator is not None:
                self.assertEqual(generator.initial_seed(), 43)
            # 两遍都必须从未删边的图出发。
            for bonds, bridges in zip(graph.bonds, batch.bridges):
                i, j = bridges[bridges[:, 0] >= 0].T
                self.assertTrue((bonds[i, j] == 1).all())
            return original(policy, batch, graph, sample=sample, generator=generator)

        def draw(probs, count, *, generator):
            # 第一遍对两个有桥的药对各删第一条。第二遍只对有三条桥的药对删第三条。
            column = 1 if generator is None else 3
            return (probs[:, column:column + 1] > 0).long() * column

        with patch.object(UnifiedBridgePolicy, "forward", observe), \
                patch("torch.multinomial", side_effect=draw), redirect_stdout(StringIO()):
            self.run_training()
        self.assertEqual(calls, [(True, True, True), (False, False, True),
                                 (False, False, False), (False, False, False)])
        fold, = (self.root / "runs").glob("*/fold-0")
        with (fold / "history.csv").open() as stream:
            pretrain, joint = csv.DictReader(stream)
        self.assertEqual(pretrain["train_cut_rate"], "")
        self.assertEqual(float(joint["sample_cuts"]), 2 / 3)
        self.assertEqual(float(joint["train_cut_rate"]), 1 / 3)
        self.assertTrue(torch.load(fold / "best.pt", weights_only=True)["sample_for_predictor"])

    def test_all_actions_only_in_first_pass_and_log_distinct_counts(self):
        self.use_archived_policy("expected_immediate_reward")
        self.use_tiny_config()
        self.config["training"].update(batch_size=3, epochs=2, warmup_epochs=0)

        def draw(probs, count, *, generator=None):
            if generator is None:
                # 第一遍直接停止，仍要试删全部 2 + 3 条有效桥边。
                return torch.zeros_like(probs[:, :1], dtype=torch.long)
            self.assertEqual(generator.initial_seed(), 43)
            self.assertFalse(torch.is_grad_enabled())
            # 第二遍从完整图开始，只删除有三条桥的药对的第三条。
            return (probs[:, 3:4] > 0).long() * 3

        with patch("torch.multinomial", side_effect=draw) as sample, redirect_stdout(StringIO()):
            self.run_training()
        self.assertEqual(sample.call_count, 3)  # 第一遍一次，第二遍两次，验证和测试都不采样。
        fold, = (self.root / "runs").glob("*/fold-0")
        with (fold / "history.csv").open() as stream:
            pretrain, joint = csv.DictReader(stream)
        self.assertEqual((pretrain["expected_reward"], pretrain["trial_cuts"]), ("", ""))
        self.assertEqual(int(joint["trial_cuts"]), 5)
        self.assertNotEqual(float(joint["expected_reward"]), 0.)
        self.assertEqual((float(joint["sample_reward"]), float(joint["sample_cuts"])), (0., 0.))
        self.assertEqual(float(joint["train_cut_rate"]), 1 / 3)
        saved = torch.load(fold / "best.pt", weights_only=True)
        self.assertEqual(saved["policy_objective"], "expected_immediate_reward")
        self.assertEqual(yaml.safe_load((fold.parent / "config.yml").read_text())["policy"], self.default_policy)

    def test_doubled_reward_and_greedy_rates(self):
        self.config["policy"].update(mode="sequential", positive_reward_scale=2.)
        self.check_greedy_rates(2.)

    def check_greedy_rates(self, scale):
        cfg = self.config
        self.use_tiny_config()
        original_scores = BridgePolicy.scores

        def scores(policy, batch, graph, step):
            # 三个药对分别直接停止、删三条、无桥。尾批只有一个药对。
            stop, edges = original_scores(policy, batch, graph, step)
            count = (batch.bridges[:, :, 0] >= 0).sum(1)
            return torch.where(count == 3, -100., 100.) + stop, edges

        with patch.object(BridgePolicy, "scores", scores), redirect_stdout(StringIO()), \
                patch("method.train.train_policy_epoch", wraps=train_policy_epoch) as updates:
            self.run_training()
        self.assertEqual([call.kwargs["positive_reward_scale"] for call in updates.call_args_list], [scale, scale])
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
        self.check_replay(BridgePolicy)

    def test_unified_policy_checkpoint_replays_same_cuts_and_predictions(self):
        self.use_archived_policy("reinforce")
        self.check_replay(UnifiedBridgePolicy)

    def test_expected_reward_checkpoint_replays_same_cuts_and_predictions(self):
        self.use_archived_policy("expected_immediate_reward")
        self.check_replay(UnifiedBridgePolicy)

    def test_discounted_checkpoint_selects_first_epoch_and_replays(self):
        self.config["policy"] = self.default_policy
        self.check_replay(UnifiedBridgePolicy)
        fold, = (self.root / "runs").glob("*/fold-0")
        saved = torch.load(fold / "best.pt", weights_only=True)
        self.assertEqual(saved["policy_objective"], "discounted_reinforce")
        self.assertEqual(yaml.safe_load((fold.parent / "config.yml").read_text())["policy"], self.default_policy)
        with (fold / "history.csv").open() as stream:
            for row in csv.DictReader(stream):
                self.assertNotIn("trial_cuts", row)
                for column in ("sample_return", "sample_reward", "sample_cuts", "train_cut_rate", "val_stop_rate"):
                    self.assertNotEqual(row[column], "")

    def test_alternating_rloo_cli_saves_resolved_settings_and_replays(self):
        # 从默认 /10 切换。先只做验证，随后用已保存的配置训练并检查成对选模与独立重评。
        self.config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yml").read_text())
        self.use_tiny_config()
        config_path = self.root / "input.yml"
        self.config.update(validation_only=True, output_root="search")
        config_path.write_text(yaml.safe_dump(self.config))
        args = ["main.py", "--config", str(config_path), "--alternating-rloo", "--fold", "0", "--device", "cpu"]
        with patch("sys.argv", args), patch("method.train.train_stages") as stages, \
                patch("method.train.evaluate_checkpoint") as test, redirect_stdout(StringIO()):
            main()
        stages.assert_not_called()
        test.assert_not_called()
        fold, = (self.root / "search").glob("*/fold-0")
        self.config = yaml.safe_load((fold.parent / "config.yml").read_text())
        self.assertNotIn("stages", self.config)
        policy = self.config["policy"]
        self.assertNotIn("reward_groups", policy)
        self.assertEqual((policy["objective"], policy["estimator"], policy["rloo_k"]),
                         ("alternating_reinforce", "rloo", 16))
        self.assertIsNone(policy["model"]["max_cuts"])
        self.assertIsNone(policy["discount"])
        self.assertTrue(policy["sample_for_predictor"])
        self.assertEqual(policy["pretrain_epochs"], 0)
        with (fold / "history.csv").open() as stream:
            for row in csv.DictReader(stream):
                self.assertNotIn("sample_return", row)
                self.assertTrue(1 <= float(row["sample_unique_graphs"]) <= 16)
                self.assertTrue(0 <= float(row["sample_advantage_rate"]) <= 1)
                self.assertTrue(0 <= float(row["sample_cut_rate"]) <= 1)
        self.config["validation_only"] = False
        policy["rloo_k"] = 3
        self.check_replay(UnifiedBridgePolicy)
        fold, = (self.root / "runs").glob("*/fold-0")
        saved = torch.load(fold / "best.pt", weights_only=True)
        self.assertEqual((saved["policy_estimator"], saved["rloo_k"]), ("rloo", 3))

    def test_invalid_alternating_rloo_settings_before_training(self):
        policy = self.config["policy"] = self.default_policy
        policy.update(objective="alternating_reinforce", estimator="rloo")
        policy["model"]["max_cuts"] = None
        for key, value in [("estimator", "discounted"), ("sample_for_predictor", False),
                           ("pretrain_epochs", 1), ("rloo_k", 1), ("model", {"max_cuts": 4})]:
            with self.subTest(key=key), patch.dict(policy, {key: value}), self.assertRaises(ValueError):
                self.run_training()
        self.assertFalse((self.root / "runs").exists())

    def test_lr_search_only_reports_validation_and_saves_both_networks(self):
        self.config.update(policy=self.default_policy, validation_only=True)
        self.use_tiny_config()
        with patch("method.train.evaluate_checkpoint") as test, redirect_stdout(StringIO()):
            self.run_training()
        test.assert_not_called()
        fold, = (self.root / "runs").glob("*/fold-0")
        saved = torch.load(fold / "best.pt", weights_only=True)
        summary = json.loads((fold.parent / "summary.json").read_text())
        self.assertIn("weights", saved)
        self.assertIn("policy_weights", saved)
        self.assertEqual(summary["folds"]["0"]["val"],
                         {"epoch": saved["epoch"], "macro_f1": saved["val_macro_f1"]})
        self.assertFalse(list(fold.glob("test_*")))

    def check_replay(self, expected_type):
        cfg = self.config
        self.use_tiny_config()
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
        if expected_type is BridgePolicy:
            # 模拟 /1 归档中尚未保存模式的权重。
            saved.pop("policy_mode", None)
            torch.save(saved, fold / "best.pt")
        else:
            self.assertEqual(saved["policy_mode"], "unified_softmax")
        pretrain = cfg["policy"]["pretrain_epochs"]
        self.assertEqual(snapshots[0][1] is None, bool(pretrain))
        self.assertEqual(saved["epoch"], pretrain + 1)
        torch.testing.assert_close(saved["weights"], snapshots[pretrain][0], atol=0, rtol=0)
        torch.testing.assert_close(saved["policy_weights"], snapshots[pretrain][1], atol=0, rtol=0)
        with (fold / "history.csv").open() as stream:
            history = list(csv.DictReader(stream))
        lr = str(cfg["policy"]["lr"])
        self.assertEqual([row["policy_lr"] for row in history], ["", lr, lr] if pretrain else [lr, lr, "0.0"])
        report = json.loads((fold / "test_controls.json").read_text())
        self.assertEqual(report["policy"], json.loads((fold / "metrics.json").read_text())["scores"]["test"])
        self.assertEqual(report["full"].keys(), report["policy"].keys())
        random = report["random"]
        self.assertEqual(len(random["repeats"]), 10)
        for key in report["policy"]:
            values = [row[key] for row in random["repeats"]]
            self.assertEqual(random["summary"][key], {"mean": mean(values), "std": stdev(values)})
        with redirect_stdout(StringIO()), patch("method.train.compare_cuts", wraps=compare_cuts) as compare:
            evaluate_checkpoint(fold / "best.pt", self.root / "data", "cpu")
        self.assertIs(type(compare.call_args.args[1]), expected_type)
        replay, = fold.glob("eval-*")
        for name in ("test_cuts.jsonl", "test_controls.json", "test_predictions.csv", "metrics.json"):
            self.assertEqual((fold / name).read_bytes(), (replay / name).read_bytes())
