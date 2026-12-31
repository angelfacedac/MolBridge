"""INV-005/OPT-001/1：模式语义、两套权重口径、Meta 分组及最小训练闭环。"""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

import reward
from method.data import DrugPair
from method.metrics import classification_metrics
from method.patterns.data import _enumerate, _meta_groups, build_data, load_data
from method.patterns.metrics import metrics, report, smooth_targets
from method.patterns.model import PatternReward, load_reward
from method.patterns.structures import fingerprint, substructures
from method.patterns.training import Batches


class PatternTest(unittest.TestCase):
    def test_connected_brics_combinations_and_fingerprints(self):
        # 两个等价乙基只计一次，两个不相邻的片段不能直接组合。
        cc, o = "[C+0]-[C+0]", "[O+0]"
        keys = substructures("CCOCC")
        self.assertEqual(keys, {cc, o, f"{cc}-{o}", f"{cc}-{o}-{cc}"})
        self.assertEqual(substructures("CC.O"), {cc, o})
        self.assertEqual(substructures("C[C@H](F)Cl"), substructures("Cl[C@H](F)C"))
        self.assertNotEqual(substructures("N"), substructures("[NH4+]"))
        self.assertIn(cc, substructures("CCNCC"))
        np.testing.assert_array_equal(fingerprint(cc), fingerprint(next(iter(substructures("CC")))))
        ring = fingerprint(next(iter(substructures("c1ccccc1"))))
        self.assertEqual(ring.shape, (2048,))
        self.assertGreaterEqual(ring.max(), 6)
        self.assertFalse(np.array_equal(ring, fingerprint(next(iter(substructures("C1CCCCC1"))))))

    def test_orientation_support_and_train_only_prior(self):
        train = [DrugPair("CCOCC", "N", 0), DrugPair("CCOCCC", "N", 0),
                 DrugPair("N", "CCOCC", 1), DrugPair("N", "CCOCCC", 2),
                 DrugPair("Cl", "F", 1)]
        meta = [DrugPair("CCOCCCC", "N", 3), DrugPair("CCOCCCCC", "N", 3)]
        data = build_data(train, meta, {})
        hist = {tuple(data.keys[xy]): counts for xy, counts in zip(data.train, data.train_counts)}
        cc, n = "[C+0]-[C+0]", "[N+0]"
        np.testing.assert_array_equal(hist[cc, n][:4], [2, 0, 0, 0])
        np.testing.assert_array_equal(hist[n, cc][:4], [0, 1, 1, 0])
        self.assertNotIn(("[Cl+0]", "[F+0]"), hist)
        np.testing.assert_allclose(data.prior[:4], [0.4, 0.4, 0.2, 0])
        self.assertTrue((data.meta_counts[:, 3] == 2).all())
        self.assertFalse(data.disjoint_counts.any())

    def test_disjoint_both_sides_of_every_training_hit(self):
        # 0×1 在 Train 命中 (0,1) 和 (0,2)。Meta 首行把药物 2 换到对侧，仍须排除。
        sources = [np.array(s) for s in [[0], [1], [0, 1], [1], [0], [1]]]
        a, b = np.array([[0, 1], [0, 2]]), np.array([[2, 3], [4, 5]])
        train, meta = (_enumerate(p, sources, 2) for p in (a, b))
        index, singleton, disjoint = _meta_groups(train, meta, a, b, len(sources))
        np.testing.assert_array_equal(index, [0])
        np.testing.assert_array_equal(singleton, [False])
        np.testing.assert_array_equal(disjoint, [False, True])

    def test_smoothing_and_weighting(self):
        prior = torch.tensor([0.2, 0.8])
        counts = torch.tensor([[8., 2.], [1., 4.], [2., 0.]])
        targets = smooth_targets(counts, prior)
        torch.testing.assert_close(targets[0], torch.tensor([5 / 7, 2 / 7]))
        torch.testing.assert_close(targets[1], prior)
        # 最后一行超出预期最多的类别是第一类，d = 1.6。
        torch.testing.assert_close(targets[2], torch.tensor([1.8, 0.8]) / 2.6)
        torch.testing.assert_close(targets.sum(1), torch.ones(3))

    def test_meta_metrics_match_explicit_hits(self):
        counts = torch.tensor([[3, 1, 0], [0, 2, 0]], dtype=torch.int32)
        logp = torch.tensor([[.6, .3, .1], [.15, .1, .75]], dtype=torch.double).log()
        actual = metrics(logp, counts)
        expected = classification_metrics([0, 0, 0, 1, 1, 1], [0, 0, 0, 0, 2, 2])
        for key in ("accuracy", "macro_f1"):
            self.assertAlmostEqual(actual[key], expected[key])
        first = -(3 * np.log(.6) + np.log(.3)) / 4
        second = -np.log(.1)
        self.assertAlmostEqual(actual["ce"], (4 * first + 2 * second) / 6)
        self.assertAlmostEqual(actual["pattern_ce"], (first + second) / 2)

    def test_meta_groups_and_lookup_fallback(self):
        # 覆盖库内纯度组、Train 单次及从未出现。分组不读取 Meta 纯度。
        from types import SimpleNamespace
        data = SimpleNamespace(
            train_counts=np.array([[2, 0], [10, 0], [1, 9], [4, 2]]),
            prior=np.array([.4, .6]), meta_counts=np.array([[1, 1]] * 6),
            train_index=np.array([0, 1, 2, 3, -1, -1]),
            singleton=np.array([False] * 4 + [True, False]),
            disjoint_counts=np.array([[1, 0]] + [[0, 0]] * 5),
        )
        result = report(data)
        for group, n in {"seen": 4, "purity_ge_90": 3, "pure": 2, "pure_2_9": 1,
                         "pure_ge_10": 1, "singleton": 1, "unseen": 1, "outside": 2}.items():
            self.assertEqual(result[group]["lookup"]["patterns"], n)
        self.assertEqual(result["disjoint"]["lookup"]["hits"], 1)
        for name in ("singleton", "unseen"):
            self.assertEqual(result[name]["prior"], result[name]["lookup"])


class RewardTrainingTest(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.train = self.root / "data/Deng/0/train.csv"
        self.train.parent.mkdir(parents=True)
        # 只建原始 train.csv。共 325 个不同药对，足以对 65 个标签分层。
        rows = [f"{'C' * (i // 25 + 2)}OCC,{'C' * (i % 25 + 2)}NCC,{i % 65}" for i in range(325)]
        self.train.write_text("smile_1,smile_2,label\n" + "\n".join(rows) + "\n")
        self.config = self.root / "reward.yml"
        self.config.write_text(yaml.safe_dump({
            "data_root": "data", "output_root": "runs", "device": "cpu",
            "model": {"hidden_dims": [16, 8], "dropout": 0.1},
            "training": {"seed": 42, "epochs": 2, "warmup_epochs": 0, "batch_size": 37,
                         "learning_rates": [0.001, 0.005], "clip_norm": 1., "weight_decay": .01},
        }))

    def cli(self, *args):
        runs = self.root / "runs"
        before = set(runs.glob("*"))
        with patch("sys.argv", ["reward.py", "--config", str(self.config), *args]), redirect_stdout(io.StringIO()):
            reward.main()
        output, = set(runs.glob("*")) - before
        return output

    def test_cache_hit_and_source_change(self):
        original = load_data(self.root / "data")
        with patch("method.patterns.data.build_data", side_effect=AssertionError):
            cached = load_data(self.root / "data")
        for key, value in vars(original).items():
            np.testing.assert_equal(value, getattr(cached, key))
        self.train.write_text(self.train.read_text().replace(",0\n", ",1\n", 1))
        changed = load_data(self.root / "data")
        self.assertNotEqual(changed.info["source"], original.info["source"])
        self.assertFalse(np.array_equal(changed.prior, original.prior))

    def test_training_selection_and_frozen_reload(self):
        output = self.cli()
        selection = json.loads((output / "selection.json").read_text())
        self.assertEqual(len(selection["candidates"]), 2)
        self.assertEqual(selection["best"], min(selection["candidates"], key=lambda x: x["meta_ce"]))
        self.assertEqual(len(list(output.rglob("*.pt"))), 2)
        for record in selection["candidates"]:
            # 两轮调度的第二轮学习率为零，同分应保留首轮。
            self.assertEqual(record["epoch"], 1)
            config = yaml.safe_load((Path(record["checkpoint"]).parent / "config.yml").read_text())
            self.assertEqual(config["training"]["lr"], record["lr"])
        path = selection["best"]["checkpoint"]
        model, state = load_reward(path)
        self.assertFalse(model.training)
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        with self.assertRaises(ValueError):
            load_reward(path, source={"wrong": True})
        data = load_data(self.root / "data")
        batch = torch.from_numpy(data.fingerprints[data.meta[:3]])
        torch.testing.assert_close(model(batch), model.mlp(torch.cat((batch[:, 0], batch[:, 1]), 1)))
        self.assertEqual(model(batch).shape, (3, 65))
        scores = json.loads((output / "metrics.json").read_text())
        self.assertAlmostEqual(scores["all"]["model"]["ce"], state["meta_ce"])
        replay = self.cli("--evaluate", path)
        self.assertEqual(scores, json.loads((replay / "metrics.json").read_text()))
        self.assertFalse(list(replay.rglob("*.pt")))
        override = self.cli("--lr", "0.002")
        chosen = json.loads((override / "selection.json").read_text())
        self.assertEqual([c["lr"] for c in chosen["candidates"]], [0.002])

    def test_equal_pattern_loss_and_optimizer_step(self):
        data = load_data(self.root / "data")
        batches = Batches(data, "cpu", training=True)
        model = PatternReward([512, 256], 0.)
        logits = model(batches.fps[batches.train])
        expected = -(batches.targets * logits.log_softmax(1)).sum(1).mean()
        old = model.mlp[0].weight.clone()
        actual = batches.train_epoch(model, torch.optim.AdamW(model.parameters()), 4096, 1.)
        self.assertAlmostEqual(actual, float(expected.detach()), places=5)
        self.assertFalse(torch.equal(old, model.mlp[0].weight))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA 不可用")
    def test_cuda_step_and_cpu_predictions(self):
        data = load_data(self.root / "data")
        batches = Batches(data, "cuda", training=True)
        model = PatternReward([512, 256], 0.1).cuda()
        loss = batches.train_epoch(model, torch.optim.AdamW(model.parameters()), 4096, 1.)
        self.assertTrue(np.isfinite(loss))
        logp = batches.predict(model, 128).cpu()
        cpu = Batches(data, "cpu", training=False).predict(model.cpu(), 128)
        torch.testing.assert_close(cpu, logp, atol=1e-5, rtol=1e-5)
