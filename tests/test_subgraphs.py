"""OPT-004/17 的子图、共享探索、终局奖励与独立重评。"""

import csv
import json
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import networkx as nx
import torch
import yaml
from torch.nn import functional as F

from main import main
from method.counterfactual.experiment import resolve
from method.counterfactual.extraction import BOND_DIM, DIM, HEADS, PARAMETERS, Extractor
from method.counterfactual.pgpe import SubgraphScorer, pgpe_step
from method.counterfactual.ridge import Proxy
from method.counterfactual.wl import BINS, WLGraphs, _local_tables
from method.data import DrugPair, molecule_graph


class SubgraphTests(unittest.TestCase):
    def setUp(self):
        self.train = [DrugPair("CCN(CC)CC", "CCOCC", 0), DrugPair("CCOC(=O)NCC", "CCN(CC)CC", 1),
                      DrugPair("CC=CC", "CCOCC", 1), DrugPair("C", "N", 0)]
        self.meta = [DrugPair("CCOCC", "CC=CC", 1), DrugPair("CCNC", "CC.C", 0)]
        self.rows = self.train + self.meta
        self.cache = {s: molecule_graph(s).to_edges() for row in self.rows for s in row[:2]}
        self.graphs = WLGraphs(self.cache, "cpu")
        self.policy = Extractor(self.graphs, self.rows)

    def test_all_connected_subsets_and_only_selected_atoms_contribute(self):
        bank = self.policy.bank
        # 独立枚举一到三片段的所有组合，排除跨断开组分及不连通的组合。
        for smiles, original in self.graphs.graphs.items():
            g = nx.Graph()
            g.add_edges_from(original.bond_index.T.tolist())
            cut = g.copy()
            cut.remove_edges_from(original.bridges.tolist())
            pieces = list(nx.connected_components(cut))
            for size in (1, 2, 3):
                candidates = [set.union(*subset) for subset in combinations(pieces, size)]
                ref = {tuple(sorted(c)) for c in candidates if nx.is_connected(g.subgraph(c))}
                indices = bank.by_size[smiles, size]
                self.assertCountEqual([bank.parts[i].atoms for i in indices], ref)
        for i, part in enumerate(bank.parts):
            graph = bank.induced_graph(i)
            raw = molecule_graph(part.drug)
            torch.testing.assert_close(graph.features, raw.features[list(part.atoms)])
            bonds = torch.zeros(len(part.atoms), len(part.atoms))
            bonds[tuple(graph.bond_index)] = graph.bond_weight
            torch.testing.assert_close(bonds, raw.bonds[list(part.atoms)][:, list(part.atoms)])
            # 在真实裁小的图上重新跑 WL，与按原图掩码查表的结果比较。
            colors = [c for _, table in _local_tables(graph._replace(bridges=graph.bridges[:0])) for c in table[0]]
            hist = torch.bincount(torch.tensor(colors), minlength=BINS).double()
            torch.testing.assert_close(bank.normalized[i], F.normalize(hist, dim=0))

    def test_seed_stop_two_steps_and_no_edge(self):
        policy = self.policy
        weights = torch.zeros(PARAMETERS)
        stopped = policy.select(weights)
        self.assertEqual(stopped.tolist(), [[policy.bank.by_size[a, 1][0], policy.bank.by_size[b, 1][0]]
                                            for a, b, _ in self.rows])
        # 唯一非零项是原始键型的得分，故有候选时总扩展，先左后右。
        weights.split(HEADS)[1][3 * DIM:3 * DIM + BOND_DIM] = 1
        expanded = policy.select(weights)
        for i, (left, right) in enumerate(expanded.tolist()):
            sizes = [len(policy.bank.parts[j].fragments) for j in (left, right)]
            available = sum(len(self.graphs.graphs[s].bridges) for s in self.rows[i][:2])
            self.assertEqual(sum(sizes), 2 + min(available, 2))
        self.assertEqual(len(policy.bank.parts[expanded[2, 0]].fragments), 2)
        self.assertEqual(len(policy.bank.parts[expanded[2, 1]].fragments), 2)
        only_atoms = Extractor(WLGraphs({"C": self.cache["C"]}, "cpu"), [DrugPair("C", "C", 0)])
        self.assertEqual(only_atoms.select(weights).tolist(), [[0, 0]])

    def test_actions_match_scalar_rollout_and_ignore_labels(self):
        policy = self.policy
        other = Extractor(self.graphs, [r._replace(label=1-r.label) for r in self.rows])
        bank = policy.bank
        generator = torch.Generator().manual_seed(7)

        def pair(a, b):
            return torch.cat((policy.x[a] + policy.x[b], policy.u[a]*policy.v[b] + policy.u[b]*policy.v[a]))

        def reference(row, weights):
            seed, expand, stop = weights.split(HEADS)
            choices = product(*(bank.by_size[s, 1] for s in row[:2]))
            a, b = max(choices, key=lambda p: seed @ pair(*p))
            for _ in range(2):
                scores = [(stop @ pair(a, b), (a, b))]
                for x, y, left in ((a, b, True), (b, a, False)):
                    for dest, add, rule in bank.moves[x].tolist():
                        if dest >= 0:
                            feat = torch.cat([policy.x[x], policy.x[add], policy.x[y],
                                              policy.bonds[rule], pair(dest, y)])
                            scores.append((expand @ feat, (dest, y) if left else (y, dest)))
                _, result = max(scores, key=lambda p: p[0])
                if result == (a, b):
                    break
                a, b = result
            return [a, b]

        for _ in range(6):
            w = torch.randn(len(self.rows), PARAMETERS, generator=generator)
            self.assertEqual(policy.select(w).tolist(), [reference(r, v) for r, v in zip(self.rows, w)])
            torch.testing.assert_close(policy.select(w[0]), other.select(w[0]))
            torch.testing.assert_close(policy.select(w[0]), policy.select(w[0].expand_as(w)))

    def test_meta_ce_matches_ordered_dual_ridge(self):
        scorer = SubgraphScorer(self.graphs, self.train, self.meta, 2)
        loss, result = scorer(torch.arange(PARAMETERS).float().sin())
        vectors = scorer.extractor.bank.normalized[result].flatten(1)
        projection = torch.cat(Proxy("cpu").projection.chunk(2, dim=1))
        train, meta = (vectors @ projection).relu().split([4, 2])
        weight = train.T @ torch.linalg.solve(train @ train.T + torch.eye(4), scorer.labels)
        expected = F.cross_entropy(meta @ weight, scorer.targets)
        torch.testing.assert_close(loss, expected, atol=1e-11, rtol=0)

    def test_antithetic_update_direction_and_budget(self):
        for independent in (False, True):
            seen = []

            def scorer(w):
                seen.append(w.clone())
                return 10 - w.sum(), None

            scorer.size = 3
            center = torch.nn.Parameter(torch.tensor([0.2, 0.3]))
            initial = center.detach().clone()
            opt = torch.optim.Adam([center], lr=0.001)
            with patch.object(opt, "step", wraps=opt.step) as step:
                pgpe_step(center, opt, scorer, 4, 0.1, independent, torch.Generator().manual_seed(7))
                step.assert_called_once()
            self.assertEqual(len(seen), 8)
            expected = torch.zeros_like(center)
            for plus, minus in zip(seen[::2], seen[1::2]):
                self.assertEqual(plus.shape, (3, 2) if independent else (2,))
                torch.testing.assert_close((plus + minus)/2, initial.expand_as(plus))
                direction = ((plus - minus) / 0.2).view(-1, 2).sum(0)
                expected += direction.sum() * direction / 4
            torch.testing.assert_close(-center.grad, expected, atol=1e-5, rtol=1e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA 不可用")
    def test_cuda_and_cpu_same_policy(self):
        cpu = SubgraphScorer(self.graphs, self.train, self.meta, 2)
        gpu = SubgraphScorer(WLGraphs(self.cache, "cuda"), self.train, self.meta, 2)
        for w in (torch.zeros(PARAMETERS), torch.arange(PARAMETERS).float().cos(),
                  torch.randn(len(self.rows), PARAMETERS, generator=torch.Generator().manual_seed(8))):
            loss, result = cpu(w)
            gpu_loss, gpu_result = gpu(w.cuda())
            torch.testing.assert_close(result, gpu_result.cpu())
            torch.testing.assert_close(loss, gpu_loss.cpu(), atol=1e-10, rtol=0)

    def test_options(self):
        options = dict(mode="subgraphs", episodes=2, lr=0.01)
        config = dict(counterfactual=options, model=dict(use_learned_graph=False, pair_readout="concat"))
        resolved = resolve(config, "Deng", [0], Path.cwd())["counterfactual"]
        self.assertEqual((resolved["paths"], resolved["sigma"], resolved["exploration"]), (4, .05, "shared"))
        for key, value in (("sigma", 0), ("sigma", float("inf")), ("paths", False),
                           ("exploration", "random"), ("exploration", "bad")):
            with self.assertRaises(ValueError):
                resolve({**config, "counterfactual": {**options, key: value}}, "Deng", [0], Path.cwd())

    def test_two_stages_best_center_replay_and_matched_random(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "data/Deng/0"
            folder.mkdir(parents=True)
            header = "smile_1,smile_2,label\n"
            (folder / "train.csv").write_text(header + "".join(
                f"{a},{b},{i % 2}\n" for a in ("CCOCC", "CCNC", "CCOC(=O)NCC")
                for i, b in enumerate(("CC=CC", "C", "O", "N"))))
            config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yml").read_text())
            config["datasets"]["Deng"]["num_classes"] = 2
            config["model"].update(hidden_dim=8, classifier_dim=8, ffn_dim=16)
            config["training"].update(epochs=2, warmup_epochs=0, batch_size=4)
            path = root / "config.yml"
            path.write_text(yaml.safe_dump(config))

            def run(*args):
                argv = ["main.py", "--config", str(path), "--device", "cpu", *map(str, args)]
                existing = set((root / "runs").glob("*/fold-0"))
                with patch.object(sys, "argv", argv), redirect_stdout(StringIO()):
                    main()
                return set((root / "runs").glob("*/fold-0")) - existing

            # 此时还没有验证集和测试集。两个模式都只能用原始训练集搜索策略。
            learn = ["--policy-lr", "0.01", "--episodes", "3", "--paths", "2", "--sigma", "0.04"]
            first, = run("--subgraphs", "shared", *learn, "--stages", "1")
            control, = run("--subgraphs", "independent", *learn, "--stages", "1")
            for directory in (first, control):
                self.assertEqual(list(directory.glob("*.pt")), [directory / "best_policy.pt"])
                options = yaml.safe_load((directory.parent / "config.yml").read_text())["counterfactual"]
                self.assertEqual((options["sigma"], options["paths"]), (0.04, 2))
                with (directory / "policy_history.csv").open() as stream:
                    history = list(csv.DictReader(stream))
                self.assertEqual(sum(int(row["fits"]) for row in history), 15)
                best = min(history, key=lambda row: float(row["meta_ce"]))
                saved = torch.load(directory / "best_policy.pt", weights_only=True)
                self.assertEqual(saved["episode"], int(best["episode"]))
                self.assertEqual(saved["meta_ce"], float(best["meta_ce"]))
                self.assertEqual(saved["exploration"], options["exploration"])
                self.assertTrue(torch.isfinite(saved["center"]).all())

            for split in ("val", "test"):
                (folder / f"{split}.csv").write_text(header + "CCN(CC)CC,CCC,0\nCC=CC,CCNC,1\n")
            stage = ["--stages", "2", "--policy-checkpoint"]
            with self.assertRaisesRegex(ValueError, "exploration"):
                run("--subgraphs", "random", *stage, control / "best_policy.pt")
            second, = run("--subgraphs", "shared", *stage, first / "best_policy.pt")
            combined, = run("--subgraphs", "shared", *learn)
            random, = run("--subgraphs", "random", *stage, first / "best_policy.pt")
            independent, = run("--subgraphs", "independent", *stage, control / "best_policy.pt")

            def sizes(directory, split):
                records = (directory / f"{split}_subgraphs.jsonl").read_text().splitlines()
                return [[len(json.loads(row)[side]["fragments"]) for side in ("left", "right")]
                        for row in records]

            for split in ("train", "val", "test"):
                self.assertEqual(sizes(second, split), sizes(random, split))
            for directory in (first, control):
                (directory / "best_policy.pt").unlink()
            for directory in (second, random, independent):
                run("--evaluate", directory / "best.pt")
                replay, = directory.glob("eval-*")
                for name in ("metrics.json", "test_predictions.csv", "test_subgraphs.jsonl",
                             "test_subgraph_stats.json"):
                    self.assertEqual((replay / name).read_bytes(), (directory / name).read_bytes())
                    if directory == second:
                        self.assertEqual((combined / name).read_bytes(), (second / name).read_bytes())
