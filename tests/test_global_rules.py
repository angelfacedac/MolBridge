"""OPT-004/16 全局接回规则、反事实回报、策略更新与冻结后的重评。"""

import csv
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import yaml
from torch.nn import functional as F

from main import main
from method.counterfactual.experiment import resolve
from method.counterfactual.rule_search import update_policy
from method.counterfactual.rules import RulePolicy, RuleScorer
from method.counterfactual.wl import WLGraphs
from method.data import DrugPair, molecule_graph
from method.data.brics import brics_graphs


class GlobalRulesTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.train = [DrugPair("CCOCC", "CC", 0), DrugPair("CCOC(=O)NCC", "CCOCC", 1),
                      DrugPair("CCNC", "O", 0), DrugPair("C", "CCNC", 1)]
        self.meta = [DrugPair("CC=CC", "CCOCC", 1), DrugPair("CCNC", "CCOC(=O)NCC", 0)]
        self.cache = {s: molecule_graph(s).to_edges() for row in self.train + self.meta for s in row[:2]}
        self.graphs = WLGraphs(self.cache, "cpu")
        self.scorer = RuleScorer(self.graphs, self.train, self.meta, 2)

    def test_train_only_order_and_global_decisions(self):
        # 前两类各覆盖两种药。乙醚有两条同类键，CCNC 重复出现，都只能各贡献一种药。
        scorer = self.scorer
        self.assertEqual(scorer.order, [(3, 4, "SINGLE"), (4, 5, "SINGLE"),
                                        (1, 3, "SINGLE"), (1, 5, "SINGLE")])
        actions = torch.tensor([[False] * 4, [True] * 4, [True, False, False, False]])
        masks = scorer.removed(actions)
        for action, row in zip(actions, masks):
            restored = [rule for rule, keep in zip(scorer.order, action) if keep]
            _, details = brics_graphs(self.cache, restored)
            # 独立检查 WL 掩码与冻结后交给 MGRM 的切分，含换侧、同类多键与无候选分子。
            for s, i in self.graphs.ids.items():
                edges = self.graphs.graphs[s].bridges.tolist()
                self.assertEqual([tuple(e) for k, e in enumerate(edges) if row[i] & (1 << k)], details[s]["cuts"])
            for records, mean in zip((self.train, self.meta), scorer.mean_cuts(action)):
                self.assertEqual(mean, sum(len(details[s]["cuts"]) for r in records for s in r[:2]) / len(records))
        self.assertEqual(masks[:, self.graphs.ids["CCOCC"]].tolist(), [3, 0, 0])
        # 只在 Meta 出现的 DOUBLE 不得参与规则排序，默认保持切断。
        self.assertEqual(masks[:, self.graphs.ids["CC=CC"]].tolist(), [1, 1, 1])

    def test_refit_both_sides_against_direct_dual_solve(self):
        # 对全部 16 套组合，按药对显式拼接再乘投影，在对偶空间独立求解。
        scorer = self.scorer
        actions = (torch.arange(16)[:, None] & (1 << torch.arange(4))) != 0
        scores = scorer(actions)
        torch.testing.assert_close(scorer._score_batch(actions), scores)
        projection = torch.cat(scorer.proxy.projection.chunk(2, dim=1))
        for action, score in zip(actions, scores):
            restored = [r for r, keep in zip(scorer.order, action) if keep]
            cut, _ = brics_graphs(self.cache, restored)
            graphs = WLGraphs(cut, "cpu")
            ids = torch.arange(len(cut))
            features = F.normalize(graphs.counts(ids, torch.zeros_like(ids)).double())
            pairs = torch.cat([features[scorer.left], features[scorer.right]], dim=1)
            x, v = (pairs @ projection).relu().split([4, 2])
            weights = x.T @ torch.linalg.solve(x @ x.T + torch.eye(4), scorer.labels)
            torch.testing.assert_close(score, F.cross_entropy(v @ weights, scorer.targets), atol=1e-11, rtol=0)

    def test_branches_preserve_prefix_then_resample_conditionally(self):
        policy = RulePolicy(39)
        # 第一步随机，后续强制重复上一步。任何分叉都必须影响其后的所有选择。
        def repeat(state, t):
            return (state[..., t - 1] + 1) / 2

        with patch.object(policy, "forward", side_effect=repeat):
            paths = policy.sample(4, torch.Generator().manual_seed(42))
        self.assertEqual(paths.shape, (4, 40, 39))
        self.assertEqual(paths[:, 0, 0].unique().numel(), 2)
        for t in range(39):
            self.assertTrue(torch.equal(paths[:, t + 1, :t], paths[:, 0, :t]))
            self.assertTrue(torch.equal(paths[:, t + 1, t:], ~paths[:, 0, t:]))

    def test_gradient_matches_two_action_expectation(self):
        policy = RulePolicy(4)
        main = torch.tensor([[True, False, False, True], [False, True, True, False]])
        ce = torch.randn(2, 5, requires_grad=True)
        actual = policy.loss(main, ce)
        expected = 0.
        for seq, losses in zip(main, ce.detach()):
            for t, restore in enumerate(seq):
                state = torch.zeros(4)
                state[:t] = 2 * seq[:t].float() - 1
                p = policy(state, t)
                cut, keep = (losses[t + 1], losses[0]) if restore else (losses[0], losses[t + 1])
                expected = expected + (p * keep + (1 - p) * cut) / len(main)
        actual.backward()
        self.assertIsNone(ce.grad)
        for param, ref in zip(policy.parameters(), torch.autograd.grad(expected, tuple(policy.parameters()))):
            torch.testing.assert_close(param.grad, ref)

    def test_one_update_with_one_path(self):
        policy = RulePolicy(4)
        opt = torch.optim.Adam(policy.parameters(), lr=0.001)
        before = policy.score[0].weight.detach().clone()
        with patch.object(opt, "step", wraps=opt.step) as step:
            main, losses, norm = update_policy(policy, opt, self.scorer, 1, torch.Generator().manual_seed(43))
            step.assert_called_once()
        self.assertEqual(main.shape, (1, 4))
        self.assertEqual(losses.shape, (1,))
        self.assertGreater(norm, 0)
        self.assertFalse(torch.equal(before, policy.score[0].weight))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA 不可用")
    def test_cuda_batched_scores_and_gradient(self):
        scorer = RuleScorer(WLGraphs(self.cache, "cuda"), self.train, self.meta, 2)
        policy = RulePolicy(4).cuda()
        paths = policy.sample(4, torch.Generator(device="cuda").manual_seed(43))
        scores = scorer(paths)
        torch.testing.assert_close(scores.cpu(), self.scorer(paths.cpu()), atol=1e-10, rtol=0)
        policy.loss(paths[:, 0], scores).backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in policy.parameters()))

    def test_config_defaults_and_invalid_paths(self):
        options = dict(mode="global_rules", episodes=1, lr=0.001)
        config = dict(counterfactual=options, model=dict(use_learned_graph=False, pair_readout="concat"))
        self.assertEqual(resolve(config, "Deng", [0], Path.cwd())["counterfactual"]["paths"], 4)
        for value in (False, 0, -1, 1.5):
            options["paths"] = value
            with self.assertRaisesRegex(ValueError, "paths"):
                resolve(config, "Deng", [0], Path.cwd())

    def test_greedy_selection_two_stages_replay_and_random_budget(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "data/Deng/0"
            folder.mkdir(parents=True)
            header = "smile_1,smile_2,label\n"
            (folder / "train.csv").write_text(header + "".join(
                f"{a},{b},{i % 2}\n" for a in ("CCOCC", "CCNC", "CCOC(=O)NCC")
                for i, b in enumerate(("C", "CC", "O", "N"))))
            config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yml").read_text())
            config["datasets"]["Deng"]["num_classes"] = 2
            config["model"].update(hidden_dim=8, classifier_dim=8, ffn_dim=16)
            config["training"].update(epochs=2, warmup_epochs=0, batch_size=3)
            path = root / "config.yml"
            path.write_text(yaml.safe_dump(config))

            def run(*args):
                argv = ["main.py", "--config", str(path), "--device", "cpu", *map(str, args)]
                existing = set((root / "runs").glob("*/fold-0"))
                with patch.object(sys, "argv", argv), redirect_stdout(StringIO()):
                    main()
                return set((root / "runs").glob("*/fold-0")) - existing

            args = ["--episodes", "3", "--paths", "2"]
            learn = ["--global-rules", "--policy-lr", "0.01", *args]
            first, = run(*learn, "--stages", "1")
            random, = run("--random-rules", *args, "--stages", "1")
            for directory in (first, random):
                with (directory / "policy_history.csv").open() as f:
                    history = list(csv.DictReader(f))
                self.assertEqual(list(directory.glob("*.pt")), [directory / "best_policy.pt"])
                saved = torch.load(directory / "best_policy.pt", weights_only=True)
                best = min(history, key=lambda row: float(row["meta_ce"]))
                self.assertEqual(saved["episode"], int(best["episode"]))
                self.assertEqual(len(history), 3)
                self.assertEqual(saved["meta_ce"], min(float(r["meta_ce"]) for r in history))
                self.assertEqual(sum(int(r["fits"]) for r in history), 3 * (2 * (1 + len(saved["rules"])) + 1))
                if directory == first:
                    policy = RulePolicy(len(saved["rules"]))
                    policy.load_state_dict(saved["rule_policy"])
                    self.assertEqual(saved["restore"], policy.greedy().tolist())
            with self.assertRaisesRegex(ValueError, "模式"):
                run("--global-rules", "--stages", "2", "--policy-checkpoint", random / "best_policy.pt")
            for split in ("val", "test"):
                (folder / (split + ".csv")).write_text(header + "CCOCC,CCC,0\nCC=CC,CCNC,1\n")
            second, = run("--global-rules", "--stages", "2", "--policy-checkpoint", first / "best_policy.pt")
            combined, = run(*learn)
            run("--evaluate", second / "best.pt")
            replay, = second.glob("eval-*")
            for name in ("metrics.json", "test_predictions.csv", "test_cuts.jsonl", "test_cut_stats.json"):
                self.assertEqual((combined / name).read_bytes(), (second / name).read_bytes())
                self.assertEqual((replay / name).read_bytes(), (second / name).read_bytes())
