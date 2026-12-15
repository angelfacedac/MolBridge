"""固定打乱只改变取到的图，保留原药对与 C24 训练流程。"""

import csv
import io
import json
import random
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import yaml

from main import main
from method.data import DrugPairBatch, DrugPairDataset, molecule_graph
from method.data.graph_shuffle import deng_graph_mapping
from method.model import MolBridge
from method.train import prepare_splits, train


class GraphShuffleTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "data"
        self.deng = self.data / "Deng"
        self.deng.mkdir(parents=True)
        # X 不参与药对，F 只在测试中出现。
        (self.deng / "drug_listxiao.csv").write_text(
            "A,C\nB,CC\nC,N\nD,CO\nE,O\nF,CCC\nX,S\n", encoding="utf-8")
        (self.deng / "newddixiao-1.csv").write_text(
            "d1,type,d2\nA,0,B\nC,1,D\nE,1,A\nF,0,A\n", encoding="utf-8")
        self.rows = {
            "train": [("C", "CC", 0), ("N", "CO", 1)],
            "val": [("O", "C", 1)],
            "test": [("CCC", "C", 0), ("C", "N", 1)],
        }
        for fold in ("0", "1"):
            folder = self.deng / fold
            folder.mkdir()
            for name, rows in self.rows.items():
                with (folder / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["smile_1", "smile_2", "label"])
                    writer.writerows(rows)
        self.config = yaml.safe_load((Path(__file__).parents[1] / "config.yml").read_text())
        self.config["datasets"]["Deng"]["num_classes"] = 2
        self.config["model"].update(hidden_dim=8, classifier_dim=8, ffn_dim=16)
        self.config["training"].update(epochs=1, warmup_epochs=0, batch_size=2)

    def test_mapping_is_reproducible_bijective_and_independent_of_training_rng(self):
        state = random.getstate()
        mappings = [deng_graph_mapping(self.deng, seed) for seed in (1, 2, 3)]
        self.assertEqual(random.getstate(), state)
        self.assertEqual(len({tuple(m.items()) for m in mappings}), 3)
        for mapping in mappings:
            self.assertEqual(set(mapping), {"C", "CC", "N", "CO", "O", "CCC"})
            self.assertCountEqual(mapping.values(), mapping.keys())
            for drug, donor in mapping.items():
                self.assertNotEqual(drug, donor)
                self.assertNotEqual(drug, mapping[donor])
        # 行顺序、标签和左右顺序都不影响同一套映射。
        (self.deng / "newddixiao-1.csv").write_text("d1,type,d2\nA,1,F\nA,0,E\nD,0,C\nB,1,A\n")
        self.assertEqual(deng_graph_mapping(self.deng, 1), mappings[0])

    def test_complete_graph_on_both_sides_and_unmodified_cache(self):
        mapping = deng_graph_mapping(self.deng, 2)
        records, cache = prepare_splits(self.data, self.deng / "0", self.rows, 2, mapping)
        for name, rows in self.rows.items():
            dataset = DrugPairDataset(records[name], cache)
            self.assertEqual(dataset.records, rows)
            for i, (a, b, y) in enumerate(rows):
                first, second, label = dataset[i]
                self.assertEqual(label, y)
                torch.testing.assert_close(first, molecule_graph(mapping[a]).to_edges())
                torch.testing.assert_close(second, molecule_graph(mapping[b]).to_edges())
        _, original = prepare_splits(self.data, self.deng / "0", self.rows, 2)
        for drug in mapping:
            torch.testing.assert_close(original[drug], molecule_graph(drug).to_edges())

    def test_invalid_mapping_fails_before_training(self):
        for seed in (-1, True, 1.5):
            with self.assertRaisesRegex(ValueError, "graph_shuffle_seed"):
                deng_graph_mapping(self.deng, seed)
        (self.deng / "newddixiao-1.csv").write_text("d1,type,d2\nA,0,B\n")
        with self.assertRaisesRegex(ValueError, "至少三种"):
            deng_graph_mapping(self.deng, 1)
        self.config["model"]["use_learned_graph"] = True
        with self.assertRaisesRegex(ValueError, "纯化学键图"):
            train(self.config, "Deng", [0], self.data, self.root / "runs", "cpu")
        self.assertFalse((self.root / "runs").exists())

    def test_two_folds_and_standalone_evaluation_use_saved_mapping(self):
        config = self.root / "config.yml"
        config.write_text(yaml.safe_dump(self.config))
        command = ["main.py", "--config", str(config), "--device", "cpu"]
        args = [*command, "--fold", "0", "1", "--graph-shuffle-seed", "3"]
        with patch.object(sys, "argv", args), redirect_stdout(io.StringIO()):
            main()

        run, = (self.root / "runs").iterdir()
        effective = yaml.safe_load((run / "config.yml").read_text())
        self.assertEqual(effective["datasets"]["Deng"]["folds"], [0, 1])
        self.assertEqual(effective["datasets"]["Deng"]["graph_shuffle_seed"], 3)
        self.assertEqual(effective["training"]["seed"], 42)
        mapping = json.loads((run / "graph_mapping.json").read_text())
        self.assertEqual(mapping, deng_graph_mapping(self.deng, 3))
        for fold in ("fold-0", "fold-1"):
            folder = run / fold
            saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
            self.assertEqual(saved["graph_mapping"], mapping)
            model = MolBridge(**saved["model_args"]).eval()
            model.load_state_dict(saved["weights"])
            # 显式传入替代分子图，独立复算概率。预测文件仍应保留原药对。
            graphs = [(molecule_graph(mapping[a]), molecule_graph(mapping[b]))
                      for a, b, _ in self.rows["test"]]
            with torch.no_grad():
                expected = model(DrugPairBatch.from_pairs(graphs)).softmax(dim=1)
            with (folder / "test_predictions.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([(r["smile_1"], r["smile_2"], int(r["label"])) for r in rows], self.rows["test"])
            actual = torch.tensor([[float(r["prob_0"]), float(r["prob_1"])] for r in rows])
            torch.testing.assert_close(actual, expected)

        # 仅复制权重，重评不能根据当前配置重新打乱。
        checkpoint = self.root / "best.pt"
        checkpoint.write_bytes((run / "fold-0/best.pt").read_bytes())
        with patch.object(sys, "argv", [*command, "--evaluate", str(checkpoint)]), redirect_stdout(io.StringIO()):
            main()
        replay, = self.root.glob("eval-*")
        for name in ("metrics.json", "test_predictions.csv"):
            self.assertEqual((replay / name).read_bytes(), (run / "fold-0" / name).read_bytes())
