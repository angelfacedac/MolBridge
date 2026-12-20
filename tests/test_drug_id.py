"""INV-003/OPT-001 的训练集编号、求和与拼接读出、独立重评。"""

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
from method.data import DrugPair, build_drug_ids, make_id_loader, read_pairs
from method.model import DrugIDModel, MolBridge
from method.train import prepare_model_and_loaders


class DrugIDTests(unittest.TestCase):
    def test_train_only_shared_ids_and_order(self):
        rows = [DrugPair("B", "A", 1), DrugPair("A", "C", 0)]
        ids = build_drug_ids(rows)
        self.assertEqual(ids, {"A": 1, "B": 2, "C": 3})
        self.assertEqual(build_drug_ids(rows[::-1]), ids)
        test = [DrugPair("C", "B", 1), DrugPair("X", "A", 0), DrugPair("X", "Y", 1)]
        loader = make_id_loader(test, ids, {"batch_size": 2, "num_workers": 0})
        (pairs, labels), (last, _) = loader
        self.assertEqual(pairs.tolist(), [[3, 2], [0, 1]])
        self.assertEqual(labels.tolist(), [1, 0])
        self.assertEqual(last.tolist(), [[0, 0]])
        self.assertEqual(len(ids), 3)

    def test_matches_bond_baseline_classifier_and_swap(self):
        torch.manual_seed(42)
        model = DrugIDModel(num_drugs=3, num_classes=65).eval()
        baseline = MolBridge(num_classes=65, use_learned_graph=False).eval()
        baseline.classifier.load_state_dict(model.classifier.state_dict())
        pairs = torch.tensor([[1, 2], [3, 3], [0, 2], [0, 0]])
        table = model.drug_embedding.weight
        expected = baseline.classifier(table[pairs[:, 0]] + table[pairs[:, 1]])
        self.assertEqual(table.shape, (4, 256))
        self.assertEqual(expected.shape, (4, 65))
        torch.testing.assert_close(model(pairs), expected)
        torch.testing.assert_close(model(pairs.flip(1)), expected)
        with self.assertRaisesRegex(ValueError, "两个药物 ID"):
            model(torch.tensor([[1, 2, 3]]))

    def test_concat_preserves_input_order_and_batch_dimension(self):
        torch.manual_seed(42)
        model = DrugIDModel(3, num_classes=65, pair_readout="concat").eval()
        table = model.drug_embedding.weight
        pairs = torch.tensor([[1, 2], [2, 1], [3, 0]])
        expected = model.classifier(torch.cat([table[pairs[:, 0]], table[pairs[:, 1]]], dim=1))
        self.assertEqual(model.classifier[0].in_features, 512)
        self.assertEqual(model.classifier[0].out_features, 256)
        torch.testing.assert_close(model(pairs), expected)
        torch.testing.assert_close(model(pairs[:1]), expected[:1])
        self.assertFalse(torch.allclose(expected[0], expected[1]))

    def test_concat_updates_both_drugs_in_one_table(self):
        torch.manual_seed(42)
        model = DrugIDModel(3, num_classes=3, hidden_dim=8, pair_readout="concat")
        logits = model(torch.tensor([[1, 2], [0, 2]]))
        torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
        grad = model.drug_embedding.weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad[1].norm().item(), 0)
        self.assertGreater(grad[2].norm().item(), 0)
        self.assertEqual(grad[[0, 3]].count_nonzero().item(), 0)

    def test_invalid_readout_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "pair_readout"):
            DrugIDModel(3, num_classes=3, pair_readout="invalid")

    def test_known_id_updates_and_unknown_stays_zero(self):
        torch.manual_seed(42)
        model = DrugIDModel(2, num_classes=3, hidden_dim=8, classifier_dim=8)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.01)
        table = model.drug_embedding.weight
        before = table.detach().clone()
        loss = torch.nn.functional.cross_entropy(model(torch.tensor([[0, 2]])), torch.tensor([1]))
        loss.backward()
        self.assertTrue(torch.isfinite(table.grad).all())
        self.assertEqual(table.grad[:2].count_nonzero().item(), 0)
        self.assertGreater(table.grad[2].norm().item(), 0)
        self.assertGreater(model.classifier[-1].weight.grad.norm().item(), 0)
        optimizer.step()
        self.assertFalse(torch.equal(before[2], table[2]))
        self.assertEqual(table[0].count_nonzero().item(), 0)

    def test_missing_id_table_fails_instead_of_fitting_test_data(self):
        with self.assertRaisesRegex(ValueError, "药物 ID 表"):
            prepare_model_and_loaders(Path("."), {"test": [DrugPair("B", "C", 1)]},
                                      {"name": "drug_id", "num_classes": 2}, {})

    def test_missing_drug_key_is_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.csv"
            path.write_text("smile_1,smile_2,label\nA,,0\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "药物标识不能为空"):
                read_pairs(path)

    def test_two_folds_replay_without_graph_or_training_files(self):
        """两种读出都应从权重恢复本折的 ID 表和分类头。"""
        for readout in ("sum", "concat"):
            with self.subTest(readout=readout):
                self.check_two_fold_replay(readout)

    def check_two_fold_replay(self, readout):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yml").read_text())
            config["model"]["pair_readout"] = readout
            config["training"].update(epochs=2, warmup_epochs=1, batch_size=2)
            path = root / "config.yml"
            path.write_text(yaml.safe_dump(config), encoding="utf-8")
            test = [("drug-B", "drug-A", 0), ("drug-C", "drug-D", 1), ("drug-X", "drug-Y", 2)]
            for fold, drug in [(0, "drug-A"), (1, "drug-C")]:
                folder = root / "data" / "Deng" / str(fold)
                folder.mkdir(parents=True)
                train = [("drug-B", drug, 0), (drug, "drug-D", 1), ("drug-D", "drug-B", 2)]
                for split, rows in {"train": train, "val": test, "test": test}.items():
                    with (folder / f"{split}.csv").open("w", newline="") as stream:
                        writer = csv.writer(stream)
                        writer.writerow(DrugPair._fields)
                        writer.writerows(rows)

            def cli(*options):
                with patch("sys.argv", ["main.py", "--device", "cpu", *options]), redirect_stdout(StringIO()):
                    with patch("method.train.prepare_molecule_cache", side_effect=AssertionError("不应读写图缓存")):
                        main()

            cli("--config", str(path), "--fold", "0", "1")
            run, = (root / "runs").glob("Deng-*")
            effective = yaml.safe_load((run / "config.yml").read_text())
            self.assertEqual(effective["datasets"]["Deng"]["folds"], [0, 1])
            self.assertEqual(effective["device"], "cpu")
            self.assertEqual(effective["model"]["name"], "drug_id")
            self.assertEqual(effective["model"]["pair_readout"], readout)
            self.assertFalse((root / "data" / "molecule_cache.pt").exists())
            for fold, ids in enumerate([{"drug-A": 1, "drug-B": 2, "drug-D": 3},
                                        {"drug-B": 1, "drug-C": 2, "drug-D": 3}]):
                out = run / f"fold-{fold}"
                checkpoint = out / "best.pt"
                saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
                self.assertEqual(saved["drug_ids"], ids)
                self.assertEqual(saved["model_args"]["pair_readout"], readout)
                width = 512 if readout == "concat" else 256
                self.assertEqual(saved["weights"]["classifier.0.weight"].shape, (256, width))
                self.assertEqual(saved["weights"]["drug_embedding.weight"].shape, (4, 256))
                self.assertTrue(all(key.startswith(("classifier.", "drug_embedding.")) for key in saved["weights"]))
                with (out / "test_predictions.csv").open() as stream:
                    predictions = list(csv.DictReader(stream))
                self.assertEqual([(r["smile_1"], r["smile_2"], int(r["label"])) for r in predictions], test)
                for row in predictions:
                    self.assertAlmostEqual(sum(float(row[f"prob_{i}"]) for i in range(65)), 1, places=5)
                (root / "data" / "Deng" / str(fold) / "train.csv").unlink()
                cli("--evaluate", str(checkpoint))
                replay, = out.glob("eval-*")
                for name in ("metrics.json", "test_predictions.csv"):
                    self.assertEqual((out / name).read_bytes(), (replay / name).read_bytes())
                scores = json.loads((out / "metrics.json").read_text())["scores"]["test"]
                self.assertIn("macro_f1", scores)
