"""OPT-004/11 的固定切分、预测器训练和独立重评。"""

import json
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import yaml

from main import main
from method.data import molecule_graph, prepare_molecule_cache
from method.data.brics import brics_graphs
from method.model import assemble_pair
from method.train import train


class BricsTests(unittest.TestCase):
    def test_cuts_only_brics_bonds_without_limit(self):
        # 乙醚只断开两条 C–O 键。第二个分子单侧就有 8 条候选键。
        ether, long_chain = "CCOCC", "CCOC(=O)NCCOC(=O)NCC"
        smiles = [ether, long_chain, "CC", "C1CC1"]
        original = {s: molecule_graph(s) for s in smiles}
        cache = {s: mol.to_edges() for s, mol in original.items()}
        graphs, details = brics_graphs(cache)

        self.assertEqual(len(details[long_chain]["cuts"]), 8)
        self.assertEqual(details[ether]["component_sizes"], [2, 2, 1])
        oxygen = original[ether].features[:, 2].nonzero().item()  # 第 3 个元素通道为 O。
        self.assertEqual(len(details[ether]["cuts"]), 2)
        self.assertTrue(all(oxygen in edge for edge in details[ether]["cuts"]))
        for s in ("CC", "C1CC1"):
            self.assertIs(graphs[s], cache[s])
            self.assertEqual(details[s]["cuts"], [])
        for s, graph in graphs.items():
            expected = original[s].bonds.clone()
            for i, j in details[s]["cuts"]:
                expected[i, j] = expected[j, i] = 0
            actual = torch.zeros_like(expected)
            actual[tuple(graph.bond_index)] = graph.bond_weight
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.equal(graph.features, original[s].features))
            self.assertTrue(torch.equal(cache[s].bond_weight, original[s].to_edges().bond_weight))

    def test_train_and_replay_use_identical_cuts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "data/Deng/0"
            folder.mkdir(parents=True)
            # 同一个分子换侧、换搭档。最后一个分子只有测试集出现，且原本就不连通。
            header = "smile_1,smile_2,label\n"
            (folder / "train.csv").write_text(header + "CCOCC,C,0\nN,CCOCC,1\n")
            (folder / "val.csv").write_text(header + "C,CCOCC,0\n")
            (folder / "test.csv").write_text(header + "CCOCC,N,0\nC,CC.CCOCC,1\n")
            cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yml").read_text())
            cfg["model"].update(hidden_dim=8, classifier_dim=8, ffn_dim=16)
            cfg["training"].update(epochs=2, warmup_epochs=0, batch_size=2)
            path = root / "config.yml"
            path.write_text(yaml.safe_dump(cfg))
            args = ["main.py", "--config", str(path), "--device", "cpu"]

            # 乙醚切后有 5 个自环和 2 条双向键，另一侧单原子有 1 个自环，共 10。
            # 测试集最后一对额外包含游离的 CC，增加 2 个自环和 1 条双向键，共 14。
            observed = []

            def check_input(pairs):
                graph = assemble_pair(pairs)
                observed.append(sorted(graph.bonds.sum((1, 2)).tolist()))
                return graph

            with patch.object(sys, "argv", [*args, "--fold", "0", "--brics"]), redirect_stdout(StringIO()), \
                    patch("method.model.assemble_pair", side_effect=check_input):
                main()
            self.assertEqual(observed, [[10, 10], [10], [10, 10], [10], [10, 14]])
            fold, = (root / "runs").glob("*/fold-0")
            saved = torch.load(fold / "best.pt", map_location="cpu", weights_only=True)
            effective = yaml.safe_load((fold.parent / "config.yml").read_text())
            self.assertTrue(saved["brics"] and effective["brics"])
            self.assertIsNone(effective["policy"])
            self.assertNotIn("stages", effective)
            self.assertNotIn("policy_weights", saved)
            self.assertEqual(effective["training"]["lr"], 0.005)
            self.assertEqual(json.loads((fold / "test_cut_stats.json").read_text()),
                             {"pairs": 2, "mean_cuts_per_pair": 2, "mean_components_per_pair": 4.5})
            cache = prepare_molecule_cache(root / "data", ["CCOCC"])
            self.assertEqual(len(cache["CCOCC"].bond_weight), 13)
            with patch.object(sys, "argv", [*args, "--evaluate", str(fold / "best.pt")]), redirect_stdout(StringIO()):
                main()
            replay, = fold.glob("eval-*")
            for name in ("metrics.json", "test_predictions.csv", "test_cuts.jsonl", "test_cut_stats.json"):
                self.assertEqual((fold / name).read_bytes(), (replay / name).read_bytes())

    def test_rejects_incompatible_training_settings(self):
        cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yml").read_text())
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for change in ({"brics": True}, {"brics": "false", "policy": None},
                           {"brics": True, "policy": None, "model": dict(cfg["model"], use_learned_graph=True)},
                           {"brics": True, "policy": None, "model": dict(cfg["model"], pair_readout="sum")}):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    train({**cfg, **change}, "Deng", [0], root / "data", root / "runs", "cpu")
            self.assertFalse((root / "runs").exists())
