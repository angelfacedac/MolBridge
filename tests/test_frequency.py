"""检查单药事件频率、回退规则、分折隔离和逐样本输出。"""

import csv
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from main import main
from method.frequency import EventFrequencies


class FrequencyTest(unittest.TestCase):
    def test_product_is_normalized_and_symmetric(self):
        train = [("A", "X", 0), ("Y", "A", 0), ("A", "Z", 1),
                 ("B", "P", 0), ("Q", "B", 1), ("R", "B", 2)]
        model = EventFrequencies(train, 3)
        for pair in [("A", "B"), ("B", "A")]:
            prediction, scores, rule = model.predict(*pair)
            self.assertEqual((prediction, rule), (0, "product"))
            np.testing.assert_allclose(scores, [2/3, 1/3, 0])

    def test_disjoint_gives_each_side_half_the_weight(self):
        model = EventFrequencies([("A", "X", 0), ("A", "Y", 1), ("Z", "B", 2)], 3)
        prediction, scores, rule = model.predict("A", "B")
        self.assertEqual((prediction, rule), (2, "disjoint"))
        np.testing.assert_allclose(scores, [0.25, 0.25, 0.5])

    def test_unseen_drugs_never_update_the_table(self):
        model = EventFrequencies([("A", "X", 0), ("A", "Y", 1), ("Z", "B", 1)], 3)
        for pair in [("A", "?"), ("?", "A")]:
            prediction, scores, rule = model.predict(*pair)
            self.assertEqual((prediction, rule), (1, "one_unseen"))
            np.testing.assert_allclose(scores, [0.5, 0.5, 0])
        prediction, scores, rule = model.predict("?", "!")
        self.assertEqual((prediction, rule), (1, "both_unseen"))
        np.testing.assert_allclose(scores, [1/3, 2/3, 0])
        self.assertNotIn("?", model.counts)

    def test_ties_use_training_counts_then_smaller_label(self):
        train = [("A", "X", 0), ("Y", "A", 1), ("B", "X", 1), ("B", "Y", 0)]
        self.assertEqual(EventFrequencies(train, 2).predict("A", "B")[0], 0)
        self.assertEqual(EventFrequencies(train + [("X", "Y", 1)], 2).predict("A", "B")[0], 1)

    def test_cli_uses_only_each_folds_train_and_preserves_test_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "frequency.yml"
            config.write_bytes((Path(__file__).resolve().parents[1] / config.name).read_bytes())
            # 两折训练标签相反，同一折内重复药对的测试标签不同。没有验证集。
            for fold in (0, 1):
                folder = root / "data" / "Deng" / str(fold)
                folder.mkdir(parents=True)
                header = "smile_1,smile_2,label\n"
                (folder / "train.csv").write_text(header + f"A,X,{fold}\nY,B,{fold}\n")
                (folder / "test.csv").write_text(header + "A,B,1\nB,A,0\nA,B,0\n")
            args = ["main.py", "--config", str(config), "--fold", "0", "1"]
            with patch("sys.argv", args), redirect_stdout(StringIO()):
                main()
            run, = (root / "runs").iterdir()
            saved = yaml.safe_load((run / "config.yml").read_text())
            self.assertEqual(saved["datasets"]["Deng"]["folds"], [0, 1])
            for fold in (0, 1):
                output = run / f"fold-{fold}"
                with (output / "test_predictions.csv").open() as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual([r["label"] for r in rows], ["1", "0", "0"])
                self.assertEqual([int(r["prediction"]) for r in rows], [fold] * 3)
                self.assertTrue(all(float(r[f"prob_{fold}"]) == 1 for r in rows))
                self.assertIn("prob_64", rows[0])
                metrics = json.loads((output / "metrics.json").read_text())
                self.assertEqual(metrics["rule_counts"], {"product": 3})
                self.assertEqual(set(metrics["split_sha256"]), {"train", "test"})
            summary = json.loads((run / "summary.json").read_text())
            self.assertAlmostEqual(summary["mean"]["test"]["accuracy"], 0.5)
            self.assertAlmostEqual(summary["std"]["test"]["accuracy"], np.std([2/3, 1/3], ddof=1))
