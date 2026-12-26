"""OPT-004/15 对照逐图 WL、逐行动作重拟合及完整两阶段重评。"""

import json
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
import yaml

from main import main
from method.counterfactual.experiment import meta_indices
from method.counterfactual.policy import CutPolicy, PairStates, policy_loss, update_policy
from method.counterfactual.ridge import Proxy, Ridge
from method.counterfactual.wl import BINS, WLGraphs, _color
from method.data import DrugPair, molecule_graph
from method.data.brics import brics_graphs


def simple_counts(graph, mask):
    """每切一次都在剩余整图上执行三次 WL，不读取任何预计算表。"""
    removed = {tuple(e) for k, e in enumerate(graph.bridges.tolist()) if mask & (1 << k)}
    colors = [_color(b"a" + x.numpy().tobytes()) for x in graph.features]
    history = list(colors)
    for t in (1, 2, 3):
        adjacent = [[] for _ in colors]
        for i, j in graph.bond_index.T.tolist():
            if i != j and (min(i, j), max(i, j)) not in removed:
                adjacent[i].append(colors[j])
        colors = [_color(bytes([t]) + c + b"".join(sorted(nb))) for c, nb in zip(colors, adjacent)]
        history.extend(colors)
    return torch.bincount(torch.tensor([int.from_bytes(h[:2], "little") % BINS for h in history]),
                          minlength=BINS).float()


class CounterfactualTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.rows = [DrugPair("CCOCC", "CC", 0), DrugPair("C", "CCOCC", 1),
                     DrugPair("CCOCC", "CCOC(=O)NCC", 0), DrugPair("C", "CC", 1)]
        self.cache = {s: molecule_graph(s).to_edges() for row in self.rows for s in row[:2]}
        self.graphs = WLGraphs(self.cache, "cpu")
        self.states = PairStates(self.graphs, self.rows, 2)
        self.policy = CutPolicy()
        self.rng = torch.Generator().manual_seed(65)

    def test_lookup_matches_recut_and_recomputed_wl(self):
        _, details = brics_graphs(self.cache)
        for smiles, graph in self.graphs.graphs.items():
            self.assertEqual(list(map(tuple, graph.bridges.tolist())), details[smiles]["cuts"])
            masks = torch.arange(1 << len(graph.bridges))
            counts = self.graphs.counts(torch.full_like(masks, self.graphs.ids[smiles]), masks)
            for k, actual in enumerate(counts):
                self.assertTrue(torch.equal(actual, simple_counts(graph, k)))
        uncuttable = WLGraphs({"CC": self.cache["CC"]}, "cpu")
        self.assertEqual(uncuttable.counts(torch.tensor([0]), torch.tensor([0])).sum().item(), 8)

    def test_signed_change_shared_scorer_and_stop(self):
        states, net = self.states, self.policy
        # 索引 2 的两侧均有候选，左侧已经切过第一条。
        p = states.probabilities(net, np.array([2]), np.array([1]), 1)[0]
        left, right = [self.graphs.graphs[s] for s in self.rows[2][:2]]
        x, y = simple_counts(left, 1), simple_counts(right, 0)
        logits = [torch.tensor(0.), torch.tensor(-torch.inf)]
        progress = torch.tensor([1 / states.size[2]], dtype=torch.float32)
        for g, base, own, other in [(left, 1, x, y), (right, 0, y, x)]:
            for k in range(base, len(g.bridges)):
                delta = simple_counts(g, base | (1 << k)) - own
                feat = torch.cat([net.molecule(own / own.norm()), net.change(delta),
                                  net.molecule(other / other.norm()), progress])
                logits.append(net.score(feat).squeeze())
        torch.testing.assert_close(p, torch.stack(logits).softmax(0))
        self.assertEqual(p[1].item(), 0)
        # 两个药对一侧可切，最后一对原本无键可切。
        with torch.no_grad():
            net.score[-1].weight.zero_()
            net.score[-1].bias.fill_(1)
        trace = states.rollout(net)
        np.testing.assert_array_equal(trace.final, states.full)
        self.assertNotIn(3, trace.pair)
        self.assertGreater(trace.depth.max(), 4)

    def test_counterfactual_prefix_all_actions_and_exact_returns(self):
        states = self.states
        with torch.no_grad():
            self.policy.score[-1].weight.zero_()
            self.policy.score[-1].bias.fill_(-1)
        # 首步全部贪心 STOP 也必须评价所有切口。
        stop = states.rollout(self.policy)
        branches = states.alternatives(self.policy, stop, self.rng)
        self.assertEqual(len(branches.action), states.size.sum() + 3)
        self.assertTrue((branches.final[branches.action == 0] == 0).all())
        with torch.no_grad():
            self.policy.score[-1].bias.fill_(1)
        trace = states.rollout(self.policy, self.rng)
        trials = states.alternatives(self.policy, trace, self.rng)
        self.assertGreater(trace.depth.max(), 0)
        for s, i in enumerate(trace.pair):
            select = trials.state == s
            self.assertEqual(select.sum(), 1 + states.size[i] - trace.depth[s])
            self.assertEqual(trials.final[select][0], trace.before[s])
            taken = select & (trials.action == trace.action[s])
            self.assertEqual(trials.final[taken].item(), trace.final[i])
            for a, mask in zip(trials.action[select], trials.final[select]):
                self.assertEqual(mask & trace.before[s], trace.before[s])
                self.assertEqual(mask & states.bits[a], states.bits[a])

        meta = PairStates(self.graphs, [DrugPair("C", "C", 1), DrugPair("CC", "CCOCC", 0)], 2)
        labels = torch.eye(2, dtype=torch.float64)[[0, 1, 0, 1]]
        targets = torch.tensor([1, 0])
        proxy = Proxy("cpu")
        m = meta.rollout(self.policy).final
        _, q = proxy.evaluate(states, meta, labels, targets, trace, m, trials)
        x = proxy.features(states, np.arange(4), trace.final)
        v = proxy.features(meta, np.arange(2), m)
        # 小样本直接在对偶空间重新拟合。不经过低秩更新，也不重用原逆矩阵。
        def refit(i, mask):
            h = x.clone()
            h[i] = proxy.features(states, np.array([i]), np.array([mask]))[0]
            w = h.T @ torch.linalg.solve(h @ h.T + torch.eye(4), labels)
            return torch.nn.functional.cross_entropy(v @ w, targets).item()

        for s, a, mask in zip(*trials):
            i = trace.pair[s]
            actual = refit(i, trace.before[s]) - refit(i, mask)
            self.assertAlmostEqual(q[s, a].item(), actual, places=7)

    def test_policy_gradient_and_one_update(self):
        logits = torch.tensor([[0., -0.2, 0.8]], requires_grad=True)
        q = torch.tensor([[0., 0.1, -0.2]], requires_grad=True)
        p = logits.softmax(1)
        loss = policy_loss(p, q)
        loss.backward()
        self.assertAlmostEqual(loss.item(), 0., places=6)
        torch.testing.assert_close(logits.grad, -p * (q - (p * q).sum()))
        self.assertIsNone(q.grad)
        trace = self.states.rollout(self.policy, self.rng)
        returns = torch.randn(len(trace.pair), len(self.states.bits))
        opt = torch.optim.Adam(self.policy.parameters(), lr=0.001)
        before = [p.detach().clone() for p in self.policy.parameters()]
        with patch.object(opt, "step", wraps=opt.step) as step:
            norm = update_policy(self.policy, opt, self.states, trace, returns)
            step.assert_called_once()
        self.assertGreater(norm, 0)
        for old, p in zip(before, self.policy.parameters()):
            self.assertFalse(torch.equal(old, p))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA 不可用")
    def test_cuda_changes_against_cpu(self):
        x, v, y, new = [torch.randn(*s, dtype=torch.double) for s in [(50, 16), (25, 16), (50, 65), (9, 16)]]
        t, i = torch.arange(25), torch.arange(9)
        gpu = Ridge(x.cuda(), y.cuda(), v.cuda(), t.cuda())
        actual = gpu.changes(i.cuda(), new.cuda())
        expected = []
        for row in i:
            h = x.clone()
            h[row] = new[row]
            expected.append(Ridge(h, y, v, t).loss.item() - gpu.loss.item())
        torch.testing.assert_close(actual.cpu(), torch.tensor(expected, dtype=torch.double), atol=1e-7, rtol=1e-5)

    def test_meta_split_keeps_all_classes_and_order(self):
        rows = [DrugPair(str(i), "B", int(i > 17)) for i in range(20)]
        train, meta = meta_indices(rows, 2)
        np.testing.assert_array_equal(meta, meta_indices(rows, 2)[1])
        self.assertEqual((len(train), len(meta)), (16, 4))
        self.assertFalse(set(train) & set(meta))
        for indices in (train, meta):
            self.assertTrue(np.all(np.diff(indices) > 0))
            self.assertEqual({rows[i].label for i in indices}, {0, 1})
        with self.assertRaises(ValueError):
            meta_indices(rows[:-1], 2)
        with self.assertRaises(ValueError):
            meta_indices([rows[0]] * 10 + [rows[-1]] * 10, 2)

    def test_two_stages_and_checkpoint_replay(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "data/Deng/0"
            folder.mkdir(parents=True)
            header = "smile_1,smile_2,label\n"
            (folder / "train.csv").write_text(header + "".join(
                f"{a},{b},{k % 2}\n" for a in ("CCOCC", "CCNC", "CCOC(=O)NCC")
                for k, b in enumerate(("C", "CC", "O", "N"))
            ))
            cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yml").read_text())
            cfg["datasets"]["Deng"]["num_classes"] = 2
            cfg["model"].update(hidden_dim=8, classifier_dim=8, ffn_dim=16)
            cfg["training"].update(epochs=2, warmup_epochs=0, batch_size=3)
            path = root / "config.yml"
            path.write_text(yaml.safe_dump(cfg))

            def run(*args):
                argv = ["main.py", "--config", str(path), "--device", "cpu", *map(str, args)]
                existing = set((root / "runs").glob("*/fold-0"))
                with patch.object(sys, "argv", argv), redirect_stdout(StringIO()):
                    main()
                return set((root / "runs").glob("*/fold-0")) - existing

            # 学习策略时验证集和测试集都还不存在。
            args = ["--counterfactual", "--episodes", "2", "--policy-lr", "0.001"]
            first, = run(*args, "--stages", "1")
            self.assertEqual(len((first / "policy_history.csv").read_text().splitlines()), 3)
            self.assertTrue((first / "policy-0001.pt").is_file())
            self.assertFalse((first / "best.pt").exists())
            for name in ("val", "test"):
                (folder / (name + ".csv")).write_text(header + "CCOCC,CCC,0\nCC,C,1\n")
            second, = run("--counterfactual", "--stages", "2", "--policy-checkpoint", first / "policy-0002.pt")
            combined, = run(*args)
            saved = torch.load(second / "best.pt", map_location="cpu", weights_only=True)
            self.assertEqual(saved["policy_episode"], 2)
            self.assertIn("wl_policy", saved)
            self.assertEqual(json.loads((second / "train_cut_stats.json").read_text())["pairs"], 12)
            effective = yaml.safe_load((combined.parent / "config.yml").read_text())
            self.assertEqual(effective["counterfactual"], {"stages": [1, 2], "lr": 0.001, "episodes": 2})
            self.assertIsNone(effective["policy"])
            run("--evaluate", second / "best.pt")
            replay, = second.glob("eval-*")
            for name in ("metrics.json", "test_predictions.csv", "test_cuts.jsonl", "test_cut_stats.json"):
                self.assertEqual((combined / name).read_bytes(), (second / name).read_bytes())
                self.assertEqual((replay / name).read_bytes(), (second / name).read_bytes())
            with (folder / "train.csv").open("a") as f:
                f.write("O,N,0\n")
            with self.assertRaisesRegex(ValueError, "train_sha256"):
                run("--counterfactual", "--stages", "2", "--policy-checkpoint", first / "policy-0002.pt")
