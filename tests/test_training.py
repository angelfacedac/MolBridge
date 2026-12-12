"""回归检查：验证集选模、测试权重和独立重评。"""

import csv
from copy import deepcopy
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from main import main
from method.data import collate_pairs, molecule_graph, read_pairs
from method.model import MolBridge
from method.topology import analyze_deng
from method.train import learning_rate, train, train_epoch


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class TrainingPipelineTest(unittest.TestCase):
    def test_saved_run_config_replays_cli_overrides(self):
        config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yml").read_text())
        config.update(data_root="inputs", output_root="artifacts", device="cpu")
        with tempfile.TemporaryDirectory() as work:
            root = Path(work).resolve()
            source = root / "experiment.yml"
            source.write_text(yaml.safe_dump(config), encoding="utf-8")

            def run_fold(config, dataset, fold, data_root, directory, device):
                self.assertTrue((directory.parent / "config.yml").is_file())
                return {"test": {"accuracy": 1.0}}

            command = ["main.py", "--config", str(source), "--dataset", "Deng_metabolism",
                       "--fold", "4", "2", "--device", "cuda"]
            with patch("method.train.train_fold", side_effect=run_fold) as folds, redirect_stdout(io.StringIO()):
                with patch.object(sys, "argv", command), patch("torch.cuda.current_device", return_value=3):
                    main()

                snapshot, = (root / "artifacts").glob("*/config.yml")
                effective = yaml.safe_load(snapshot.read_text(encoding="utf-8"))
                expected = deepcopy(config)
                expected.update(dataset="Deng_metabolism", device="cuda:3", data_root=str(root / "inputs"),
                                output_root=str(root / "artifacts"))
                expected["datasets"]["Deng_metabolism"]["folds"] = [4, 2]
                self.assertEqual(effective, expected)

                with patch.object(sys, "argv", ["main.py", "--config", str(snapshot)]):
                    main()

            actual = [(call.args[1], call.args[2], call.args[3], str(call.args[5]))
                      for call in folds.call_args_list]
            self.assertEqual(actual, [("Deng_metabolism", i, root / "inputs", "cuda:3") for i in (4, 2)] * 2)
            self.assertEqual(len(list((root / "artifacts").glob("*/config.yml"))), 2)
            self.assertEqual(yaml.safe_load(source.read_text(encoding="utf-8")), config)

    def test_metabolism_subset_trains_and_replays(self):
        config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yml").read_text())
        config.update(device="cpu")
        config["model"].update(hidden_dim=8, classifier_dim=8, ffn_dim=16, num_layers=1, dropout=0)
        config["training"].update(epochs=1, warmup_epochs=0, batch_size=4)
        raw_rows = [("CO", "N", 38), ("excluded", "invalid", 17), ("C", "CC", 0),
                    ("CCOCC", "CCCOCC", 8), ("CN", "O", 12)]
        expected = [("CO", "N", 3), ("C", "CC", 0), ("CCOCC", "CCCOCC", 1), ("CN", "O", 2)]
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            fold = root / "data" / "Deng" / "0"
            fold.mkdir(parents=True)
            for split in ("train", "val", "test"):
                with (fold / f"{split}.csv").open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["smile_1", "smile_2", "label"])
                    writer.writerows(raw_rows)
            config_path = root / "config.yml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            command = ["main.py", "--config", str(config_path), "--dataset", "Deng_metabolism", "--fold", "0"]
            with patch.object(sys, "argv", command), redirect_stdout(io.StringIO()):
                main()

            output, = (root / "runs").glob("Deng_metabolism-*/fold-0")
            checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
            self.assertEqual((checkpoint["source"], checkpoint["labels"]), ("Deng", [0, 8, 12, 38]))
            self.assertEqual(checkpoint["model_args"]["num_classes"], 4)
            self.assertEqual(checkpoint["model_args"]["cross_propagation"], "independent")
            report = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(report["labels"], [0, 8, 12, 38])
            self.assertIsNotNone(report["scores"]["test"]["macro_aupr"])
            test_rows = read_rows(output / "test_predictions.csv")
            self.assertEqual([(r["smile_1"], r["smile_2"], int(r["label"])) for r in test_rows], expected)
            self.assertEqual([col for col in test_rows[0] if col.startswith("prob_")],
                             ["prob_0", "prob_1", "prob_2", "prob_3"])

            # 重评只需要数据根目录，标签映射与数据集来源从权重读取。
            config_path.write_text("data_root: data\ndevice: cpu\n", encoding="utf-8")
            command = ["main.py", "--config", str(config_path), "--evaluate", str(output / "best.pt")]
            with patch.object(sys, "argv", command), redirect_stdout(io.StringIO()):
                main()
            replay, = output.glob("eval-*")
            for name in ("metrics.json", "test_predictions.csv"):
                self.assertEqual((replay / name).read_bytes(), (output / name).read_bytes())

    def test_sparse_joint_training_checkpoint_replay_and_topology(self):
        config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yml").read_text())
        config.update(device="cpu")
        config["datasets"]["Deng"].update(num_classes=2, folds=[0])
        config["model"].update(hidden_dim=8, classifier_dim=8, ffn_dim=16, num_layers=3, dropout=0,
                               cross_propagation="joint", cross_edge_density=0.2, cross_edge_seed=7)
        config["training"].update(epochs=1, warmup_epochs=0, batch_size=2)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            data = root / "data"
            fold = data / "Deng" / "0"
            fold.mkdir(parents=True)
            rows = "smile_1,smile_2,label\nCCCCCC,CCNO,0\nCC,CCC,1\nC,C,0\n"
            for split in ("train", "val", "test"):
                (fold / f"{split}.csv").write_text(rows, encoding="utf-8")
            config_path = root / "config.yml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            with patch.object(sys, "argv", ["main.py", "--config", str(config_path)]), redirect_stdout(io.StringIO()):
                main()

            output, = (root / "runs").glob("Deng-*/fold-0")
            saved = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
            self.assertEqual(saved["model_args"]["cross_edge_density"], 0.2)
            self.assertEqual(saved["model_args"]["cross_edge_seed"], 7)
            # 重评文件的模型配置来自权重，当前配置的默认密度和边序无法覆盖它。
            config["model"].update(cross_edge_density=1.0, cross_edge_seed=42)
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            command = ["main.py", "--config", str(config_path), "--evaluate", str(output / "best.pt")]
            with patch.object(sys, "argv", command), redirect_stdout(io.StringIO()):
                main()
            replay, = output.glob("eval-*")
            for name in ("metrics.json", "test_predictions.csv"):
                self.assertEqual((replay / name).read_bytes(), (output / name).read_bytes())

            topology = analyze_deng(data, [0], [0.0, 0.2, 1.0], saved["model_args"]["cross_edge_seed"])
            metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
            full = topology["densities"][1.0]["folds"][0]
            self.assertEqual(full["test_sha256"], metrics["split_sha256"]["test"])
            self.assertEqual(full["metrics"]["coverage_round_1"], {"mean": 1.0, "undefined_pairs": 0})
            self.assertEqual(full["metrics"]["shortened_ratio"]["undefined_pairs"], 1)

    def test_label_subset_mapping_follows_config_order(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "pairs.csv"
            path.write_text("smile_1,smile_2,label\nCO,N,0\nC,CC,38\nO,C,8\n", encoding="utf-8")
            self.assertEqual(read_pairs(path, 2, labels=[38, 0]), [("CO", "N", 1), ("C", "CC", 0)])
            with self.assertRaisesRegex(ValueError, "num_classes.*labels"):
                read_pairs(path, 3, labels=[38, 0])
            with self.assertRaisesRegex(ValueError, "互不重复"):
                read_pairs(path, 2, labels=[38, 38])
            with self.assertRaisesRegex(ValueError, "没有符合 labels"):
                read_pairs(path, 2, labels=[12, 13])

    def test_best_checkpoint_and_independent_evaluation(self):
        """三轮含同分与退步，早停关闭，选中首个最佳权重并独立重评。"""
        pairs = [("CO", "N", 0), ("C", "CC", 1), ("CN", "O", 0)]
        splits = {
            "train": pairs,
            "val": [("O", "CCC", 0)],
            "test": pairs,
            "s1": pairs[::-1],
            "s2": pairs[1:] + pairs[:1],
        }
        test_splits = ["test", "s1", "s2"]
        config = {
            "data_root": "data", "output_root": "runs", "device": "cpu", "dataset": "tiny",
            "datasets": {"tiny": {"num_classes": 2, "folds": [0], "test_splits": test_splits}},
            "model": {"hidden_dim": 8, "classifier_dim": 8, "ffn_dim": 16,
                      "num_layers": 2, "dropout": 0, "cross_propagation": "joint"},
            "training": {"seed": 42, "batch_size": 2, "num_workers": 0, "lr": 0.001,
                         "weight_decay": 0, "clip_norm": 1.0, "epochs": 3, "warmup_epochs": 1, "patience": 0},
        }
        epoch_classes = iter([0, 0, 1])
        observed_learning_rates = []

        def train_with_distinct_predictions(model, loader, optimizer, device, *, clip_norm):
            observed_learning_rates.append(optimizer.param_groups[0]["lr"])
            self.assertEqual(clip_norm, config["training"]["clip_norm"])
            loss = train_epoch(model, loader, optimizer, device, clip_norm=clip_norm)
            # 仅固定这三轮的输出类别，真实的验证指标、选模、保存和重载全部照常执行。
            head = model.classifier[-1]
            with torch.no_grad():
                head.weight.zero_()
                head.bias.zero_()
                head.bias[next(epoch_classes)] = 1
            return loss

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            fold = root / "data" / "tiny" / "0"
            fold.mkdir(parents=True)
            for name, rows in splits.items():
                with (fold / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["smile_1", "smile_2", "label"])
                    writer.writerows(rows)
            config_path = root / "config.yml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            command = ["main.py", "--config", str(config_path), "--device", "cpu"]

            with patch.object(sys, "argv", [*command, "--fold", "0"]), redirect_stdout(io.StringIO()):
                with patch("method.train.train_epoch", side_effect=train_with_distinct_predictions):
                    main()

            output, = (root / "runs").glob("*/fold-0")
            saved = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
            self.assertEqual(saved["model_args"]["cross_propagation"], "joint")
            self.assertIn("query.weight", saved["weights"])
            self.assertIn("key.weight", saved["weights"])
            history = read_rows(output / "history.csv")
            self.assertEqual([float(row["val_macro_f1"]) for row in history], [1.0, 1.0, 0.0])
            self.assertEqual(observed_learning_rates, [0.001, 0.001, 0.0])
            self.assertEqual([float(row["lr"]) for row in history], observed_learning_rates)
            manifest = json.loads((output.parent / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["config"], config)
            report = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(report["epoch"], 1)
            self.assertTrue((root / "data" / "molecule_cache.pt").is_file())
            with patch("method.data.cache.molecule_graph", side_effect=AssertionError("重评应使用持久化缓存")):
                with patch.object(sys, "argv", [*command, "--evaluate", str(output / "best.pt")]), redirect_stdout(io.StringIO()):
                    main()

            replay, = output.glob("eval-*")
            self.assertEqual((replay / "metrics.json").read_bytes(), (output / "metrics.json").read_bytes())
            for name in test_splits:
                with self.subTest(split=name):
                    filename = f"{name}_predictions.csv"
                    rows = read_rows(output / filename)
                    observed = [(row["smile_1"], row["smile_2"], int(row["label"])) for row in rows]
                    self.assertEqual(observed, splits[name])
                    self.assertEqual([int(row["prediction"]) for row in rows], [0] * len(observed))
                    self.assertEqual(list(rows[0]), ["smile_1", "smile_2", "label", "prediction", "prob_0", "prob_1"])
                    for row in rows:
                        self.assertAlmostEqual(float(row["prob_0"]), 0.7310586, places=6)
                        self.assertAlmostEqual(float(row["prob_1"]), 0.2689414, places=6)
                    self.assertAlmostEqual(report["scores"][name]["macro_auroc"], 0.5)
                    self.assertAlmostEqual(report["scores"][name]["macro_aupr"], 0.5)
                    self.assertEqual((replay / filename).read_bytes(), (output / filename).read_bytes())


class TrainingStrategyTest(unittest.TestCase):
    def test_default_config_matches_c24(self):
        config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yml").read_text())
        self.assertEqual(config["dataset"], "Deng")
        self.assertEqual(config["datasets"]["Deng"]["folds"], [0, 1, 2, 3, 4])
        self.assertEqual(config["training"], {
            "seed": 42, "batch_size": 512, "num_workers": 0, "lr": 0.005,
            "weight_decay": 0.01, "clip_norm": 1.0, "epochs": 200,
            "warmup_epochs": 5, "patience": 0,
        })
        self.assertEqual(config["model"], {
            "hidden_dim": 256, "classifier_dim": 256, "ffn_dim": 2048,
            "num_layers": 3, "dropout": 0.1, "cross_propagation": "independent",
            "cross_edge_density": 1.0, "cross_edge_seed": 42, "cross_edge_selection": "random",
        })

    def test_c24_learning_rate_and_short_runs(self):
        rates = [learning_rate(epoch, peak_lr=0.005, epochs=200, warmup_epochs=5)
                 for epoch in range(1, 201)]
        for epoch, expected in {1: 0.001, 2: 0.002, 5: 0.005, 6: 0.005,
                                103: 0.0025, 200: 0.0}.items():
            with self.subTest(epoch=epoch):
                self.assertAlmostEqual(rates[epoch - 1], expected, places=15)
        self.assertTrue(all(a <= b for a, b in zip(rates[:5], rates[1:5])))
        self.assertTrue(all(a > b for a, b in zip(rates[5:-1], rates[6:])))
        self.assertEqual(learning_rate(1, peak_lr=0.005, epochs=1, warmup_epochs=0), 0.005)
        self.assertEqual(learning_rate(2, peak_lr=0.005, epochs=2, warmup_epochs=0), 0.0)

    def test_clipped_adamw_update_matches_reference(self):
        """对照原 C24 的逐批更新，验证裁剪位置、AdamW 权重和尾批。"""
        torch.manual_seed(42)
        model = MolBridge(2, hidden_dim=8, classifier_dim=8, ffn_dim=16,
                          num_layers=1, dropout=0.1)
        reference = deepcopy(model)
        samples = [(molecule_graph("CO"), molecule_graph("N"), 0),
                   (molecule_graph("C"), molecule_graph("CC"), 1),
                   (molecule_graph("CN"), molecule_graph("O"), 0)]
        loader = torch.utils.data.DataLoader(samples, batch_size=2, shuffle=True,
                                             collate_fn=collate_pairs)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.01)
        expected_optimizer = torch.optim.AdamW(reference.parameters(), lr=0.005, weight_decay=0.01)
        torch.manual_seed(17)
        actual_loss = train_epoch(model, loader, optimizer, "cpu", clip_norm=0.05)
        torch.manual_seed(17)
        reference.train()
        expected_loss, original_norms = 0.0, []
        for pairs, labels in loader:
            expected_optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(reference(pairs), labels)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.05, error_if_nonfinite=True)
            original_norms.append(norm.item())
            expected_optimizer.step()
            expected_loss += loss.item() * len(labels)
        self.assertGreater(max(original_norms), 0.05)
        self.assertAlmostEqual(actual_loss, expected_loss / len(samples), places=15)
        for actual, expected in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_nonfinite_gradients_do_not_update_weights(self):
        model = MolBridge(2, hidden_dim=8, classifier_dim=8, ffn_dim=16,
                          num_layers=1, dropout=0)
        with torch.no_grad():
            model.atom_encoder[0].weight.fill_(float("nan"))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
        loader = torch.utils.data.DataLoader(
            [(molecule_graph("CO"), molecule_graph("N"), 0)], collate_fn=collate_pairs)
        with patch.object(optimizer, "step") as step:
            with self.assertRaisesRegex(RuntimeError, "non-finite"):
                train_epoch(model, loader, optimizer, "cpu", clip_norm=1.0)
            step.assert_not_called()

    def test_invalid_training_settings_fail_before_run_creation(self):
        config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yml").read_text())
        invalid_settings = [("epochs", 0), ("patience", -1), ("batch_size", 0),
                            ("warmup_epochs", -1), ("warmup_epochs", 200),
                            ("lr", 0), ("lr", float("nan")),
                            ("weight_decay", -1), ("clip_norm", 0)]
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for key, value in invalid_settings:
                with self.subTest(key=key, value=value):
                    invalid = deepcopy(config)
                    invalid["training"][key] = value
                    with self.assertRaises(ValueError):
                        train(invalid, "Deng", [0], root / "data", root / "runs", "cpu")
                    self.assertFalse((root / "runs").exists())
