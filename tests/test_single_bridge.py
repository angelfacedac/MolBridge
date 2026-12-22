"""OPT-004/2 的选边分布、梯度和两个阶段的复现。"""

import csv
import json
import math
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import yaml
from torch.utils.data import DataLoader

from method.cut_analysis import uniform_single_cut
from method.data import collate_pairs, molecule_graph
from method.metrics import batch_loss
from method.model import MolBridge, assemble_pair
from method.policy import SingleBridgePolicy, cut_bridges
from method.train import evaluate, evaluate_checkpoint, train, train_policy_epoch, train_soft_epoch


def make_loader(*pairs):
    rows = [(molecule_graph(a), molecule_graph(b), i % 3) for i, (a, b) in enumerate(pairs)]
    return DataLoader(rows, batch_size=len(rows), collate_fn=collate_pairs)


class SingleBridgeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.policy = SingleBridgePolicy(hidden_dim=8, ffn_dim=16)
        self.model = MolBridge(num_classes=3, hidden_dim=8, ffn_dim=16, classifier_dim=8,
                               use_learned_graph=False, pair_readout="concat")
        self.loader = make_loader(("C1CC1", "N"), ("CC1CC1", "O"), ("CCO", "CN"))
        self.batch, self.labels = next(iter(self.loader))
        self.full = assemble_pair(self.batch)

    def test_soft_graph_is_expectation_of_hard_graphs(self):
        batch, full = self.batch, self.full
        self.assertFalse(hasattr(self.policy, "stop"))
        logits = torch.tensor([[1., 2., 3.], [0., 9., 9.], [1., 2., 3.]])
        with patch.object(self.policy, "encode", return_value=(None, None, logits)):
            p = self.policy.log_probs(batch, full).exp()
            soft = self.policy.soft_graph(batch, full)
            greedy = self.policy(batch, full)
            sampled = self.policy(batch, full, sample=True)
        torch.testing.assert_close(p[0], torch.zeros(3))
        torch.testing.assert_close(p[1], torch.tensor([1., 0., 0.]))
        torch.testing.assert_close(p[2], logits[2].softmax(0))
        self.assertEqual(greedy.removed.tolist(), [[False]*3, [True, False, False], [False, False, True]])
        for path in (greedy, sampled):
            self.assertEqual(path.removed.sum(1).tolist(), [0, 1, 1])
            self.assertEqual(path.log_prob[:2].tolist(), [0., 0.])
            torch.testing.assert_close(path.log_prob[2], p[2, path.removed[2]].log().squeeze())
        torch.testing.assert_close(soft.bonds[:2], greedy.graph.bonds[:2])
        expected = torch.zeros_like(full.bonds[2])
        for j in range(3):
            mask = torch.zeros_like(greedy.removed)
            mask[2, j] = True
            expected += p[2, j] * cut_bridges(full, batch.bridges, mask).bonds[2]
        torch.testing.assert_close(soft.bonds[2], expected)
        torch.testing.assert_close((full.bonds - soft.bonds).sum((1, 2)), torch.tensor([0., 2., 2.]))

    def test_no_bridges_skip_policy_but_train_predictor(self):
        loader = make_loader(("C1CC1", "N"))
        batch, _ = next(iter(loader))
        graph = assemble_pair(batch)
        torch.testing.assert_close(self.policy.soft_graph(batch, graph).bonds, graph.bonds)
        self.assertFalse(uniform_single_cut(batch.bridges, torch.Generator()).any())
        for sample in (True, False):
            path = self.policy(batch, graph, sample=sample)
            torch.testing.assert_close(path.graph.bonds, graph.bonds)
            self.assertEqual(path.log_prob.item(), 0.)
        opt = torch.optim.AdamW(self.model.parameters())
        action_opt = torch.optim.AdamW(self.policy.parameters())
        train_soft_epoch(self.model, self.policy, loader, opt, action_opt, "cpu", clip_norm=1.)
        self.assertTrue(opt.state)
        self.assertEqual(train_policy_epoch(self.model, self.policy, loader, action_opt, "cpu",
                                            clip_norm=1.), (0., 0.))
        self.assertFalse(action_opt.state)

    def test_soft_gradient_and_exact_reinforce_update(self):
        model, policy = self.model, self.policy
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        action_opt = torch.optim.SGD(policy.parameters(), lr=0.01)
        train_soft_epoch(model, policy, self.loader, opt, action_opt, "cpu", clip_norm=1.)
        for net in (model, policy):
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
            self.assertGreater(net.atom_encoder[0].weight.grad.norm().item(), 0.)
        self.assertGreater(policy.edge[-1].weight.grad.norm().item(), 0.)

        # 固定随机种子，逐项对照实际采样、逐药对奖励和策略的参数更新。
        model.eval()
        frozen = deepcopy(model.state_dict())
        torch.manual_seed(17)
        path = policy(self.batch, self.full, sample=True)
        with torch.no_grad():
            before = batch_loss(model(self.batch, self.full), self.labels, reduction="none")
            after = batch_loss(model(self.batch, path.graph), self.labels, reduction="none")
        expected = torch.autograd.grad(-((before - after) * path.log_prob).mean(), tuple(policy.parameters()))
        self.assertTrue(any(g.norm() > 0 for g in expected))
        model.train()
        torch.manual_seed(17)
        # DataLoader 的迭代器使用独立随机源，避免影响策略采样。
        self.loader.generator = torch.Generator()
        reward, cuts = train_policy_epoch(model, policy, self.loader, action_opt,
                                          "cpu", clip_norm=1000.)
        self.assertAlmostEqual(reward, (before - after).mean().item())
        self.assertAlmostEqual(cuts, 2 / 3)
        for param, grad in zip(policy.parameters(), expected):
            torch.testing.assert_close(param.grad, grad)
        torch.testing.assert_close(model.state_dict(), frozen, atol=0, rtol=0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertFalse(model.training)

    def test_uniform_random_is_over_both_molecules(self):
        bridges = self.batch.bridges.repeat_interleave(3000, dim=0)
        choices = uniform_single_cut(bridges, torch.Generator().manual_seed(42))
        self.assertEqual(choices[:3000].sum().item(), 0)
        self.assertTrue(choices[3000:6000, 0].all())
        self.assertTrue((choices[3000:].sum(1) == 1).all())
        counts = choices[6000:].sum(0)
        self.assertTrue(((counts - 1000).abs() < 100).all())


class TwoStageTrainingTests(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yml").read_text())
        # /2 的归档配置不含正收益倍率，两个阶段都保持原来的训练规则。
        self.cfg["policy"] = {
            "mode": "soft_then_hard", "pretrain_epochs": 100, "lr": 0.002,
            "model": {"hidden_dim": 64, "ffn_dim": 256, "num_layers": 2},
        }
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def run_training(self):
        train(self.cfg, "Deng", [0], self.root / "data", self.root / "runs", "cpu")

    def test_invalid_two_stage_settings(self):
        policy = self.cfg["policy"]
        for obj, key, value in [(policy, "pretrain_epochs", 0), (policy, "pretrain_epochs", 195),
                                (policy, "positive_reward_scale", 2.0),
                                (policy, "mode", "unknown"), (policy["model"], "max_cuts", 1)]:
            with self.subTest(key=key), patch.dict(obj, {key: value}), self.assertRaises(ValueError):
                self.run_training()
        self.assertFalse((self.root / "runs").exists())

    def test_stage_boundary_and_five_controls_replay(self):
        data = self.root / "data" / "Deng" / "0"
        data.mkdir(parents=True)
        for name in ("train", "val", "test"):
            (data / f"{name}.csv").write_text("smile_1,smile_2,label\nCCO,CN,0\nCC,O,1\nC1CC1,N,2\n")
        self.cfg["training"].update(epochs=5, warmup_epochs=0, batch_size=2)
        self.cfg["model"].update(hidden_dim=8, ffn_dim=16, classifier_dim=8)
        self.cfg["policy"].update(pretrain_epochs=2)
        self.cfg["policy"]["model"].update(hidden_dim=8, ffn_dim=16)
        snapshots = []

        def validate(model, loader, device, *, policy, soft=False):
            self.assertEqual(soft, len(snapshots) < 2)
            self.assertTrue(all(p.requires_grad == soft for p in model.parameters()))
            result = evaluate(model, loader, device, policy=policy, soft=soft)
            snapshots.append((deepcopy(model.state_dict()), deepcopy(policy.state_dict())))
            result[0]["macro_f1"] = 1.0 if soft else 0.7  # 预训练排除，同分保留首次。
            return result

        with patch("method.train.evaluate", side_effect=validate), redirect_stdout(StringIO()):
            self.run_training()
        fold, = (self.root / "runs").glob("*/fold-0")
        saved = torch.load(fold / "best.pt", weights_only=True)
        self.assertEqual((saved["pretrain_epoch"], saved["epoch"]), (2, 3))
        for model, _ in snapshots[1:]:
            torch.testing.assert_close(saved["weights"], model, atol=0, rtol=0)
        torch.testing.assert_close(saved["pretrain_policy_weights"], snapshots[1][1], atol=0, rtol=0)
        torch.testing.assert_close(saved["policy_weights"], snapshots[2][1], atol=0, rtol=0)
        self.assertTrue(any(not torch.equal(v, snapshots[2][1][k]) for k, v in snapshots[1][1].items()))
        with (fold / "history.csv").open() as stream:
            history = list(csv.DictReader(stream))
        self.assertEqual([row["lr"] for row in history], ["0.005", "0.0", "", "", ""])
        self.assertEqual([row["policy_lr"] for row in history], ["0.002", "0.0", "0.002", "0.001", "0.0"])
        rows = [json.loads(line) for line in (fold / "val_pretrain.jsonl").read_text().splitlines()]
        self.assertEqual([row["bridges"] for row in rows], [3, 1, 0])
        self.assertTrue(0 < rows[0]["entropy"] <= math.log(3))
        self.assertEqual(rows[1]["max_probability"], 1.)
        self.assertIsNone(rows[2]["entropy"])
        report = json.loads((fold / "test_controls.json").read_text())
        random = report["random"]
        self.assertEqual(len(random["repeats"]), 100)
        self.assertEqual(random["summary"]["macro_f1"]["mean"], mean(r["macro_f1"] for r in random["repeats"]))
        for row in [report["pretrain_soft"], report["pretrain_hard"], report["policy"], *random["repeats"]]:
            self.assertAlmostEqual(row["accuracy"] - report["full"]["accuracy"],
                                   (row["wrong_to_right"] - row["right_to_wrong"]) / 3)
        with redirect_stdout(StringIO()):
            evaluate_checkpoint(fold / "best.pt", self.root / "data", "cpu")
        replay, = fold.glob("eval-*")
        for name in ("test_pretrain.jsonl", "test_cuts.jsonl", "test_controls.json",
                     "test_predictions.csv", "metrics.json"):
            self.assertEqual((fold / name).read_bytes(), (replay / name).read_bytes())
