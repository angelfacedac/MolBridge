"""用临时的两折小数据走通选模、训练和重评，不依赖真实数据目录。"""

import csv
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from statistics import stdev
from unittest.mock import patch

import torch
import yaml

from main import main
from method.local_experiment import select
from method.local_pairs import RULES
from method.train import evaluate_checkpoint


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def run_cli(config_path, *args):
    argv = ["main.py", "--config", str(config_path), "--device", "cpu", *map(str, args)]
    with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
        main()


class LocalExperimentTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "data"
        self.path = self.root / "local.yml"
        config = yaml.safe_load((Path(__file__).parents[1] / "local.yml").read_text(encoding="utf-8"))
        self.assertEqual(config["learning_rates"], [0.0005, 0.001, 0.005, 0.01])
        config["datasets"]["Deng"].update(num_classes=2, folds=[0, 1])
        config["model"].update(hidden_dim=8, classifier_dim=8, ffn_dim=16, block_size=96)
        config["training"].update(batch_size=2, epochs=2, warmup_epochs=1)
        self.path.write_text(yaml.safe_dump(config), encoding="utf-8")
        self.config = config
        self.output = self.root / config["output_root"]
        self.write_split(0, "train", ["CO,N,0", "C,CC,1", "CN,O,0"])
        self.write_split(0, "val", ["CO,C,0", "N,N,1"])

    def write_split(self, fold, split, rows):
        path = self.data / "Deng" / str(fold) / f"{split}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("smile_1,smile_2,label\n" + "\n".join(rows) + "\n", encoding="utf-8")

    def test_validate_then_freeze_rule_and_reuse_fold_zero(self):
        # 搜索时尚无任何 test.csv，其他折也不存在。
        run_cli(self.path, "--search")
        runs = list(self.output.iterdir())
        self.assertEqual(len(runs), 4)
        for run in runs:
            folder = run / "fold-0"
            self.assertEqual(set(json.loads((folder / "split_hashes.json").read_text())), {"train", "val"})
            self.assertFalse((folder / "test_predictions.csv").exists())
            history = read_csv(folder / "history.csv")
            self.assertEqual(len(history), 2 * len(RULES))
            for rule in RULES:
                rows = [row for row in history if row["rule"] == rule]
                first_best = max(rows, key=lambda r: float(r["val_macro_f1"]))
                saved = torch.load(folder / f"best-{rule}.pt", weights_only=True)
                self.assertEqual(saved["epoch"], int(first_best["epoch"]))
                self.assertEqual(saved["val_macro_f1"], float(first_best["val_macro_f1"]))
                torch.testing.assert_close(saved["log_prior"].exp(), torch.tensor([2/3, 1/3]))
        ranking = select(self.config, runs, self.data)
        self.assertEqual(len(ranking), 16)
        best = ranking[0]
        self.assertEqual(best, min(ranking, key=lambda r: (-r["val_macro_f1"], r["epoch"], r["lr"], r["rule"])))
        with self.assertRaisesRegex(ValueError, "--finish"):
            evaluate_checkpoint(Path(best["checkpoint"]), self.data, "cpu")

        self.write_split(1, "train", ["CO,N,1", "C,CC,0", "CN,O,1"])
        self.write_split(1, "val", ["CO,C,1", "N,N,0"])
        for fold in (0, 1):
            self.write_split(fold, "test", ["O,CCC,1", "C,N,0", "NO,C,1"])
        run_cli(self.path, "--finish", *runs)
        run, = set(self.output.iterdir()) - set(runs)
        selected = json.loads((run / "selection.json").read_text())["selected"]
        self.assertEqual(best, selected)
        config = yaml.safe_load((run / "config.yml").read_text())
        self.assertEqual(config["rules"], [best["rule"]])
        self.assertEqual(config["training"]["lr"], best["lr"])
        self.assertFalse((run / "fold-0/history.csv").exists())
        original = torch.load(best["checkpoint"], weights_only=True)
        fold0 = torch.load(run / "fold-0/best.pt", weights_only=True)
        torch.testing.assert_close(fold0["weights"], original["weights"], rtol=0, atol=0)
        fold1 = torch.load(run / "fold-1/best.pt", weights_only=True)
        self.assertEqual((fold1["rule"], fold1["peak_lr"]), (best["rule"], best["lr"]))
        torch.testing.assert_close(fold1["log_prior"].exp(), torch.tensor([1/3, 2/3]))
        summary = json.loads((run / "summary.json").read_text())
        f1 = [r["test"]["macro_f1"] for r in summary["folds"].values()]
        self.assertAlmostEqual(summary["sample_std"]["test"]["macro_f1"], stdev(f1))
        for fold in ("fold-0", "fold-1"):
            folder = run / fold
            run_cli(self.path, "--evaluate", folder / "best.pt")
            repeat, = folder.glob("eval-*")
            csv_name = "test_predictions.csv"
            self.assertEqual((folder / csv_name).read_bytes(), (repeat / csv_name).read_bytes())
            rows = read_csv(folder / csv_name)
            self.assertEqual([r["smile_1"] for r in rows], ["O", "C", "NO"])
            for row in rows:
                self.assertAlmostEqual(float(row["prob_0"]) + float(row["prob_1"]), 1, places=6)

    def test_incomplete_or_mismatched_search_is_rejected(self):
        run_cli(self.path, "--search", "--lr", 0.001)
        run, = self.output.iterdir()
        config = yaml.safe_load((run / "config.yml").read_text())
        self.assertEqual(config["training"]["lr"], 0.001)
        self.assertEqual(config["datasets"]["Deng"]["folds"], [0])
        with self.assertRaisesRegex(ValueError, "所有学习率"):
            select(self.config, [run], self.data)
        with self.assertRaisesRegex(ValueError, "每个学习率"):
            select(self.config, [run, run], self.data)
        self.write_split(0, "val", ["CO,C,1", "N,N,0"])
        with self.assertRaisesRegex(ValueError, "验证集已改变"):
            select(self.config, [run], self.data)
