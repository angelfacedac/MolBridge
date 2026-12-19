"""固定打乱只改变取图，核对重新选模、独立重评、四组共同子集和尺度顺序。"""

import csv
import io
import json
import random
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from main import main
from method.data import DrugPairBatch, molecule_graph
from method.data.graph_shuffle import deng_graph_mapping
from method.local_analysis import (
    REPEATS, analyze, common_subset, group_positions, predict_combinations, sample_indices,
)
from method.local_pairs import LocalPairModel
from method.train import prepare_splits


class LocalShuffleTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "data"
        self.folder = self.data / "Deng"
        (self.folder / "0").mkdir(parents=True)
        # 末端不同的长链同时有 U 和 S。最后一种药只在测试出现。
        self.drugs = ["CCCCCCCCC" + s for s in ("O", "N", "Cl", "F", "Br", "I")]
        (self.folder / "drug_listxiao.csv").write_text(
            "".join(f"{i},{s}\n" for i, s in enumerate(self.drugs)) + "6,C\n")
        (self.folder / "newddixiao-1.csv").write_text("d1,type,d2\n0,1,1\n2,1,3\n4,0,5\n")
        splits = {"train": [(0, 1, 0), (2, 3, 1), (4, 0, 0)],
                  "val": [(2, 4, 0), (1, 3, 1)],
                  "test": [(3, 0, 1), (5, 0, 0), (1, 4, 0)]}
        for name, rows in splits.items():
            (self.folder / "0" / f"{name}.csv").write_text(
                "smile_1,smile_2,label\n" + "".join(f"{self.drugs[a]},{self.drugs[b]},{y}\n" for a, b, y in rows))
        config = yaml.safe_load((Path(__file__).parents[1] / "local.yml").read_text())
        self.assertEqual(config["shuffle"]["lr"], 0.01)
        config["datasets"]["Deng"]["num_classes"] = 2
        config["training"].update(batch_size=2, epochs=2, warmup_epochs=1)
        config["model"].update(hidden_dim=8, ffn_dim=16, classifier_dim=8, block_size=2000)
        self.config = self.root / "local.yml"
        self.config.write_text(yaml.safe_dump(config))
        self.output = self.root / config["shuffle"]["output_root"]

    def cli(self, *args):
        argv = ["main.py", "--config", str(self.config), "--device", "cpu", *map(str, args)]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            main()

    def test_shuffle_is_independent_and_does_not_change_records_or_disk_cache(self):
        state = random.getstate()
        maps = [deng_graph_mapping(self.folder, seed) for seed in (1, 2, 3)]
        self.assertEqual(random.getstate(), state)
        self.assertEqual(len({tuple(m.items()) for m in maps}), 3)
        splits = ["train", "val", "test"]
        for mapping in maps:
            self.assertCountEqual(mapping, self.drugs)
            self.assertCountEqual(mapping.values(), self.drugs)
            for a, b in mapping.items():
                self.assertNotIn(a, (b, mapping[b]))
            rows, cache = prepare_splits(self.data, self.folder / "0", splits, 2, mapping)
            original, real = prepare_splits(self.data, self.folder / "0", splits, 2)
            self.assertEqual(rows, original)
            for a, b in mapping.items():
                torch.testing.assert_close(cache[a], molecule_graph(b).to_edges())
                torch.testing.assert_close(real[a], molecule_graph(a).to_edges())

    def test_invalid_cli_does_not_start_training(self):
        for options in [("4",), ("1", "--fold", "1"), ("1", "--search"), ("1", "--lr", "0.005"),
                        ("2", "--dataset", "Ryu")]:
            with self.assertRaises(SystemExit):
                self.cli("--graph-shuffle-seed", *options)
        self.assertFalse(self.output.exists())

    def test_shuffle_checkpoint_replays_without_mapping_files(self):
        self.cli("--graph-shuffle-seed", 2)
        run, = self.output.iterdir()
        fold = run / "fold-0"
        effective = yaml.safe_load((run / "config.yml").read_text())
        self.assertEqual(effective["datasets"]["Deng"]["folds"], [0])
        self.assertEqual(effective["training"]["seed"], 42)
        self.assertEqual(effective["graph_shuffle_seed"], 2)
        self.assertEqual(effective["rules"], ["B"])
        self.assertNotIn("learning_rates", effective)
        mapping = json.loads((run / "graph_mapping.json").read_text())
        self.assertEqual(mapping, deng_graph_mapping(self.folder, 2))
        saved = torch.load(fold / "best.pt", weights_only=True)
        self.assertEqual((saved["rule"], saved["peak_lr"], saved["graph_shuffle_seed"]), ("B", 0.01, 2))
        self.assertEqual(saved["graph_mapping"], mapping)
        torch.testing.assert_close(saved["log_prior"].exp(), torch.tensor([2/3, 1/3]))
        with (fold / "history.csv").open() as stream:
            history = list(csv.DictReader(stream))
        self.assertEqual([r["rule"] for r in history], ["B", "B"])
        self.assertEqual(saved["epoch"], int(max(history, key=lambda r: float(r["val_macro_f1"]))["epoch"]))

        # 独立取替代图复算概率，CSV 按原药物和原标签写出。
        model = LocalPairModel(**saved["model_args"]).eval()
        model.load_state_dict(saved["weights"])
        rows, _ = prepare_splits(self.data, self.folder / "0", ["test"], 2)
        pairs = [(molecule_graph(mapping[a]), molecule_graph(mapping[b])) for a, b, _ in rows["test"]]
        with torch.no_grad():
            expected = model(DrugPairBatch.from_pairs(pairs), saved["log_prior"], ("B",))["B"].softmax(-1)
        predictions = fold / "test_predictions.csv"
        with predictions.open() as stream:
            output = list(csv.DictReader(stream))
        self.assertEqual([(r["smile_1"], r["smile_2"], int(r["label"])) for r in output], rows["test"])
        actual = torch.tensor([[float(r["prob_0"]), float(r["prob_1"])] for r in output])
        torch.testing.assert_close(actual, expected)
        copy = self.root / "standalone.pt"
        torch.save(saved, copy)
        (self.folder / "drug_listxiao.csv").unlink()
        self.cli("--evaluate", copy)
        repeated, = self.root.glob("eval-*/test_predictions.csv")
        self.assertEqual(predictions.read_bytes(), repeated.read_bytes())

    def test_common_sample_and_all_scales_for_real_and_three_mappings(self):
        self.cli("--graph-shuffle-seed", 1)
        path, = self.output.glob("*/fold-0/best.pt")
        saved = torch.load(path, weights_only=True)
        saved.pop("graph_mapping")
        saved.pop("graph_shuffle_seed")
        # 用同一组小权重验证兼容 /1 的旧格式。
        for seed in (None, 1, 2, 3):
            if seed is not None:
                saved.update(graph_shuffle_seed=seed, graph_mapping=deng_graph_mapping(self.folder, seed))
            copy = self.root / "analysis.pt"
            torch.save(saved, copy)
            with redirect_stdout(io.StringIO()):
                report = json.loads(analyze(copy, self.data, "cpu").read_text())
            self.assertEqual(report["graph_shuffle_seed"], seed)
            self.assertEqual(report["common_indices"], [0, 2])
            self.assertEqual(len(report["repeats"]), 20)
            self.assertEqual(len(report["scales"]), 17)
            if seed == 1:
                original = json.loads((path.parent / "metrics.json").read_text())["scores"]["test"]
                for metric, value in report["scales"]["all"].items():
                    self.assertEqual(value, original[metric])
        saved["graph_shuffle_seed"] = 1
        torch.save(saved, copy)
        with self.assertRaisesRegex(ValueError, "映射"):
            analyze(copy, self.data, "cpu")

    def test_only_training_owners_count_and_all_groups_must_qualify(self):
        sig = {"a": [0, 1, 1], "b": [0, 2], "c": [1, 3], "d": [4]}
        identity = {k: k for k in sig}
        # 同药重复两次仍为 U，未训练药物 c 不计入。替图后按训练中实际出现的图重算。
        self.assertEqual(group_positions({"a", "b"}, sig, identity)["a"], ([1, 2], [0]))
        swapped = {"a": "a", "b": "c", "c": "b", "d": "d"}
        self.assertEqual(group_positions({"a", "b"}, sig, swapped)["a"], ([0], [1, 2]))
        with patch("method.local_analysis.third_order_ids", side_effect=lambda graph, ids: graph):
            maps = {None: identity, 1: swapped, 2: identity, 3: {**identity, "a": "d", "d": "a"}}
            with self.assertRaisesRegex(ValueError, "共同"):
                common_subset([("a", "b", 0)], [("a", "b", 0)], sig, maps)

    def test_ordered_scale_grid_and_shared_draws(self):
        rng = random.Random(17)
        samples = sample_indices(([1], [0]), ([2, 1], [0]), rng)
        self.assertEqual(len(samples), REPEATS)
        for uu, us, su, ss in samples:
            self.assertEqual((uu[0], us, su, ss), (1, (1, 0), (0, uu[1]), (0, 0)))
        z = torch.randn(2 * 4 * 3 * 4, 5, generator=torch.Generator().manual_seed(10))
        prior = torch.tensor([.15, .25, .25, .15, .2]).log()
        pred = predict_combinations(z, 2, 3, prior, samples)
        scores = (z.softmax(-1).log() - prior).reshape(8, 12, 5)
        expected = [scores.mean((0, 1)).argmax()]
        expected += [scores[a::4, b::4].mean((0, 1)).argmax() for a in range(4) for b in range(4)]
        expected += [scores[4*i+3, 4*j+3].argmax() for draw in samples for i, j in draw]
        torch.testing.assert_close(pred, torch.stack(expected))
