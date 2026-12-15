"""INV-003/OPT-003/2 的单药得分、训练和独立重评。"""

import csv
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from main import main
from method.model import AdditiveDrugScores
from method.train import batch_loss


CONFIG = Path(__file__).resolve().parents[1] / "additive.yml"


class AdditiveDrugScoresTest(unittest.TestCase):
    def test_only_one_zero_initialized_table_and_exact_sum(self):
        model = AdditiveDrugScores(num_drugs=2, num_classes=3)
        self.assertEqual(list(dict(model.named_parameters())), ["scores.weight"])
        table = model.scores.weight
        self.assertEqual(table.shape, (3, 3))
        self.assertEqual(table.count_nonzero().item(), 0)
        with torch.no_grad():
            table[1] = torch.tensor([1., 2., -3.])
            table[2] = torch.tensor([-2., 1., 4.])
        pairs = torch.tensor([[1, 2], [2, 1], [1, 0], [0, 0], [2, 2]])
        expected = torch.tensor([[-1., 3., 1.], [-1., 3., 1.], [1., 2., -3.],
                                 [0., 0., 0.], [-4., 2., 8.]])
        torch.testing.assert_close(model(pairs), expected)
        with self.assertRaisesRegex(ValueError, "两个药物 ID"):
            model(torch.tensor([[1, 2, 1]]))

    def test_cross_entropy_updates_both_drugs_but_not_unknown(self):
        model = AdditiveDrugScores(2, 3)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
        logits = model(torch.tensor([[1, 2], [0, 1]]))
        loss = batch_loss(logits, torch.tensor([0, 1]))
        loss.backward()
        # 初始概率均为 1/3，药物 1 接收两个样本的梯度，药物 2 仅接收第一个。
        expected = torch.tensor([[0., 0., 0.], [-1., -1., 2.], [-2., 1., 1.]]) / 6
        torch.testing.assert_close(model.scores.weight.grad, expected)
        optimizer.step()
        self.assertEqual(model.scores.weight[0].count_nonzero().item(), 0)
        self.assertTrue((model.scores.weight[1:] != 0).all())

    def test_training_config_matches_deng_id_experiment(self):
        config = yaml.safe_load(CONFIG.read_text())
        base = yaml.safe_load(CONFIG.with_name("config.yml").read_text())
        self.assertEqual(config["model"], {"name": "additive_id"})
        self.assertEqual(config["dataset"], "Deng")
        self.assertEqual(config["datasets"]["Deng"], base["datasets"]["Deng"])
        self.assertEqual(config["training"], {**base["training"], "lr": 0.02})

    def test_train_select_and_replay_on_tiny_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = yaml.safe_load(CONFIG.read_text())
            config.update(output_root="runs")
            config["training"].update(epochs=3, warmup_epochs=1, batch_size=2)
            path = root / "config.yml"
            path.write_text(yaml.safe_dump(config))
            folder = root / "data" / "Deng" / "0"
            folder.mkdir(parents=True)
            for split, rows in {
                "train": "A,B,0\nB,C,1\nC,A,2\n",
                "val": "C,B,1\nV,A,0\n",
                "test": "B,A,0\nA,X,1\nX,Y,2\n",
            }.items():
                (folder / f"{split}.csv").write_text("smile_1,smile_2,label\n" + rows)

            def run(*args):
                with patch("sys.argv", ["main.py", *args]), redirect_stdout(StringIO()):
                    main()

            run("--config", str(path), "--fold", "0")
            directory, = (root / "runs").iterdir()
            out = directory / "fold-0"
            saved = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
            self.assertEqual(saved["drug_ids"], {"A": 1, "B": 2, "C": 3})
            with (out / "history.csv").open() as stream:
                history = list(csv.DictReader(stream))
            best = max(history, key=lambda row: float(row["val_macro_f1"]))
            self.assertEqual(saved["epoch"], int(best["epoch"]))
            table = saved["weights"]["scores.weight"]
            self.assertEqual(table.shape, (4, 65))
            with (out / "test_predictions.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            actual = torch.tensor([[float(r[f"prob_{i}"]) for i in range(65)] for r in rows])
            logits = torch.stack([table[1] + table[2], table[1], torch.zeros(65)])
            torch.testing.assert_close(actual, logits.softmax(dim=1))
            self.assertIn("macro_aupr", json.loads((out / "metrics.json").read_text())["scores"]["test"])
            (folder / "train.csv").unlink()
            run("--evaluate", str(out / "best.pt"), "--device", "cpu")
            replay, = out.glob("eval-*")
            for name in ("metrics.json", "test_predictions.csv"):
                self.assertEqual((out / name).read_bytes(), (replay / name).read_bytes())
