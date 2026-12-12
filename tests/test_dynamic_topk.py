"""验证动态跨药选边、梯度和逐轮结构统计。"""

import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

from main import main as run_training
from method.data import DrugPairBatch, molecule_graph
from method.model import MolBridge
from method.topology import dynamic_pair_topology, main as run_topology


class DynamicTopKTest(unittest.TestCase):
    def make_model(self, density=0.01, **kwargs):
        settings = dict(num_classes=2, hidden_dim=2, ffn_dim=8, classifier_dim=4, dropout=0.0,
                        cross_propagation="joint", cross_edge_selection="topk", cross_edge_density=density)
        settings.update(kwargs)
        return MolBridge(**settings)

    def test_one_selected_edge_keeps_full_softmax_gradients(self):
        model = self.make_model()
        with torch.no_grad():
            for projection in (model.query, model.key):
                projection.weight.copy_(torch.eye(2))
                projection.bias.zero_()
        left = torch.tensor([[[1., 0.], [-1., 0.]]], requires_grad=True)
        right = torch.tensor([[[2., 0.], [0., 0.]]], requires_grad=True)
        padding = torch.zeros((1, 2), dtype=torch.bool)
        valid_edges = torch.ones((1, 2, 2), dtype=torch.bool)
        trace = []
        left_cross, right_cross = model._topk_messages(
            left, right, padding, padding, valid_edges, torch.tensor([1]), trace,
        )
        left_weight = torch.sigmoid(torch.tensor(math.sqrt(2)))
        right_weight = torch.sigmoid(torch.tensor(2 * math.sqrt(2)))
        torch.testing.assert_close(trace[0].edges, torch.tensor([[[True, False], [False, False]]]))
        torch.testing.assert_close(left_cross[0, 0, 0], 2 * left_weight)
        torch.testing.assert_close(right_cross[0, 0, 0], right_weight)
        torch.testing.assert_close(left_cross[0, 1], torch.zeros(2))
        torch.testing.assert_close(right_cross[0, 1], torch.zeros(2))
        self.assertFalse(trace[0].edges.requires_grad)
        left_cross.sum().backward()
        for projection in (model.query, model.key):
            self.assertTrue(torch.isfinite(projection.weight.grad).all())
            self.assertGreater(projection.weight.grad.abs().sum().item(), 0)
        # 未选中的发送原子仍参与 Softmax 的分母。
        self.assertNotEqual(right.grad[0, 1, 0].item(), 0.0)

    def test_every_round_reranks_normalized_weights_and_skips_padding(self):
        model = self.make_model(num_layers=2)
        left = molecule_graph("CC")
        right = molecule_graph("CO")
        larger = molecule_graph("C" * 15)
        batch = DrugPairBatch.from_pairs([(left, right), (larger, larger)])
        # 首轮第一个药对的原始最高双向分数位于 (0, 0)，归一化后最高的是 (1, 1)。
        a = torch.zeros(2, 15, 15)
        b = torch.zeros_like(a)
        a[0, :2, :2] = torch.tensor([[3., 4.], [0., 2.]])
        b[0, :2, :2] = torch.tensor([[10., 10.], [0., 5.]])
        changed_a = a.clone()
        changed_a[0, :2, :2] = torch.tensor([[3., -4.], [0., -2.]])
        changed_b = b.clone()
        changed_b[0, :2, :2] = torch.tensor([[10., 0.], [0., -5.]])
        # 给补位原子高分，验证无效边仍会被排除。
        a[0, 2:, 2:] = b[0, 2:, 2:] = 100.
        trace = []
        with patch.object(model, "_cross_scores", side_effect=[a, b, changed_a, changed_b]) as scores:
            self.assertEqual(model(batch, trace=trace).shape, (2, 2))
        self.assertEqual(scores.call_count, 4)
        self.assertFalse(torch.equal(scores.call_args_list[0].args[0], scores.call_args_list[2].args[0]))
        self.assertEqual(trace[0].edges[0].nonzero().tolist(), [[1, 1]])
        self.assertEqual(trace[1].edges[0].nonzero().tolist(), [[0, 0]])
        for step in trace:
            self.assertEqual(step.edges.sum(dim=(1, 2)).tolist(), [1, 3])

    def test_all_planned_densities_match_random_edge_counts(self):
        pairs = [(molecule_graph("C" * 10), molecule_graph("C" * 10)),
                 (molecule_graph("CO"), molecule_graph("CCCCCC"))]
        for density in (1e-20, 0.01, 0.05, 0.07, 0.2, 0.5, 0.8):
            with self.subTest(density=density), torch.inference_mode():
                model = self.make_model(density, num_layers=1).eval()
                batch = DrugPairBatch.from_pairs(pairs, cross_edge_density=density)
                trace = []
                model(batch, trace=trace)
                expected = torch.bincount(batch.cross_edges.indices[0], minlength=len(pairs))
                torch.testing.assert_close(trace[0].edges.sum(dim=(1, 2)), expected)

    def test_zero_and_full_match_existing_paths(self):
        batch = DrugPairBatch.from_pairs([(molecule_graph("CCO"), molecule_graph("NC"))])
        for density in (0, 1):
            with self.subTest(density=density), torch.inference_mode():
                baseline = self.make_model(density, cross_edge_selection="random")
                topk = self.make_model(density)
                topk.load_state_dict(baseline.state_dict())
                torch.testing.assert_close(topk(batch), baseline(batch), rtol=0, atol=0)

    def test_temporal_coverage_uses_only_edges_available_at_each_round(self):
        indices = torch.arange(5)
        bonds = ((indices[:, None] - indices[None, :]).abs() <= 1).float()
        graph = molecule_graph("CCCCC")._replace(bonds=bonds).to_edges()
        first = np.zeros((5, 5), dtype=bool)
        first[0, 0] = True
        second = np.zeros((5, 5), dtype=bool)
        second[4, 4] = True
        early_mass = np.array([0.5, 0., 0., 0., 0.])
        late_mass = np.array([0., 0., 0., 0., 0.5])
        ratios = dynamic_pair_topology(graph, graph, [
            (first, early_mass, early_mass), (second, late_mass, late_mass), (second, late_mass, late_mass),
        ])
        self.assertEqual([ratios[f"coverage_round_{step}"] for step in (1, 2, 3)], [0.2, 0.6, 1.0])
        self.assertEqual([ratios[f"shortened_ratio_round_{step}"] for step in (1, 2, 3)], [0.0, 0.0, 0.0])
        self.assertEqual(ratios["retained_attention_mass_round_2"], 0.1)

    def test_training_evaluation_and_topology_use_checkpoint_settings(self):
        config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yml").read_text(encoding="utf-8"))
        config.update(device="cpu")
        config["datasets"]["Deng"].update(num_classes=2, folds=[0])
        config["model"].update(hidden_dim=8, ffn_dim=16, classifier_dim=8, dropout=0.0, cross_propagation="joint",
                               cross_edge_selection="topk", cross_edge_density=0.01)
        config["training"].update(epochs=1, warmup_epochs=0, batch_size=2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fold = root / "data" / "Deng" / "0"
            fold.mkdir(parents=True)
            for split in ("train", "val", "test"):
                (fold / f"{split}.csv").write_text(
                    "smile_1,smile_2,label\nCCCCCC,CCNO,0\nCC,CCC,1\nC,C,0\n", encoding="utf-8",
                )
            config_path = root / "config.yml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            with patch.object(sys, "argv", ["main.py", "--config", str(config_path)]), redirect_stdout(StringIO()):
                with patch("method.data.pair.cross_edge_indices", side_effect=AssertionError("Top-K 不在组批时选边")):
                    run_training()

            output, = (root / "runs").glob("Deng-*/fold-0")
            checkpoint = output / "best.pt"
            report = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
            saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
            self.assertEqual(saved["model_args"]["cross_edge_selection"], "topk")
            self.assertEqual(saved["model_args"]["cross_edge_density"], 0.01)
            self.assertIn("macro_f1", report["scores"]["test"])
            # 重评只从配置读取数据路径，选边模式与密度来自权重。
            config_path.write_text("data_root: data\ndevice: cpu\n", encoding="utf-8")
            with patch.object(sys, "argv", ["main.py", "--config", str(config_path), "--evaluate", str(checkpoint)]):
                with redirect_stdout(StringIO()):
                    run_training()
            replay, = output.glob("eval-*")
            for name in ("metrics.json", "test_predictions.csv"):
                self.assertEqual((replay / name).read_bytes(), (output / name).read_bytes())

            topology = root / "topology.json"
            args = ["topology", "--config", str(config_path), "--checkpoint", str(checkpoint), "--output", str(topology)]
            with patch.object(sys, "argv", args):
                run_topology()
            summary = json.loads(topology.read_text(encoding="utf-8"))
            metrics = summary["densities"]["0.01"]["folds"]["0"]
            self.assertEqual(metrics["test_sha256"], report["split_sha256"]["test"])
            self.assertEqual(metrics["epoch"], report["epoch"])
            self.assertEqual(metrics["pairs"], 3)
            self.assertEqual(metrics["metrics"]["coverage_round_1"]["mean"], (0.2 + 0.4 + 1) / 3)
            for step in (1, 2, 3):
                self.assertIn(f"shortened_ratio_round_{step}", metrics["metrics"])
                self.assertIn(f"retained_attention_mass_round_{step}", metrics["metrics"])
