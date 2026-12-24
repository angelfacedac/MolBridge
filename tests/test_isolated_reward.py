"""OPT-004/10、/12、/13 的单侧隔离、路径收益、固定切分和三阶段选模。"""

import csv
import json
import sys
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import yaml

from main import main
from method.cut_analysis import describe_cuts
from method.data import DrugPair, collate_pairs, make_loader, molecule_graph
from method.fixed_cuts import fixed_loader, greedy_masks
from method.isolated_reward import SideRewards, drug_groups, exclude_group, grouped_loader, isolated_path, reward_ids
from method.metrics import batch_loss
from method.model import MolBridge, assemble_pair
from method.policy import UnifiedBridgePolicy, cut_bridges
from method.train import evaluate_checkpoint, isolated_epoch, train, train_epoch


def tiny_predictor():
    return MolBridge(3, hidden_dim=8, ffn_dim=16, classifier_dim=8,
                     pair_readout="concat", use_learned_graph=False)


class IsolatedRewardTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.settings = dict(batch_size=3, num_workers=0)
        self.records = [DrugPair("CCC", "CO", 0), DrugPair("CC", "N", 1),
                        DrugPair("CCC", "CC", 2), DrugPair("C1CC1", "N", 1)]
        self.cache = {s: molecule_graph(s).to_edges() for r in self.records for s in r[:2]}
        self.judges = [tiny_predictor().eval().requires_grad_(False) for _ in range(2)]
        self.policy = UnifiedBridgePolicy(hidden_dim=8, ffn_dim=16)
        self.pairs, self.labels = collate_pairs([(self.cache[a], self.cache[b], y) for a, b, y in self.records])
        self.groups = torch.tensor([[0, 1], [1, 0], [0, 0], [0, 0]])

    def test_partition_and_shuffle(self):
        val = [DrugPair("CN", "N", 0)]
        groups = drug_groups(self.records, val, 42, 3)
        self.assertEqual(groups, drug_groups(self.records[::-1], val, 42, 3))
        self.assertEqual(set(groups), set(self.cache) | {"CN"})
        self.assertEqual(sorted(sum(groups[s] == g for s in self.cache) for g in range(3)), [1, 2, 2])
        for k in range(3):
            for rows in (self.records, val):
                self.assertEqual(exclude_group(rows, groups, k),
                                 [r for r in rows if k not in (groups[r[0]], groups[r[1]])])
        rows = [r._replace(label=i) for i, r in enumerate(self.records)]
        expected = reward_ids(rows, groups, [{0, 2}, {1}, {0, 1, 2}])
        for _, indices, ids in grouped_loader(rows, self.cache, self.settings, expected, shuffle=True):
            self.assertEqual(ids.tolist(), [list(expected[i]) for i in indices])

    def test_mask_only_changes_the_unseen_side(self):
        groups = {"CCC": 0, "CO": 1, "CC": 1, "N": 0, "C1CC1": 0}
        ids = reward_ids(self.records, groups, [{1}, {0}])
        self.assertEqual(ids, [(-1, 1), (-1, 0), (-1, -1), (0, 0)])
        full = assemble_pair(self.pairs)
        cut = cut_bridges(full, self.pairs.bridges, self.pairs.bridges[:, :, 0] >= 0)
        original = torch.tensor([[groups[a], groups[b]] for a, b, _ in self.records])
        baseline = SideRewards(self.judges, original, self.pairs, full, self.labels)(cut)
        actual = SideRewards(self.judges, torch.tensor(ids), self.pairs, full, self.labels)(cut)
        self.assertTrue((baseline[0] != 0).all())
        torch.testing.assert_close(actual, baseline.masked_fill(torch.tensor(ids) < 0, 0))
        # 验证集独有的标签不能让任何预测器获得评分资格。
        unseen = reward_ids([DrugPair("CO", "N", 9)], groups, [{1}, {0}])
        self.assertEqual(unseen, [(-1, -1)])

    def test_masked_sampled_path_keeps_other_side_credit(self):
        # 先切无效的左侧，再切有效的右侧。最后 STOP 延续有效侧收益。
        ids = torch.full_like(self.groups, -1)
        ids[0, 1] = 1
        draws = [torch.tensor(t).view(-1, 1) for t in [[1, 1, 0, 0], [3, 0, 0, 0], [0, 0, 0, 0]]]
        with patch("torch.multinomial", side_effect=draws):
            loss, rewards, cuts, returns = isolated_path(
                self.policy, self.judges, self.pairs, self.labels, ids, sample=True, discount=0.9)
        full = assemble_pair(self.pairs)
        mask = torch.zeros_like(self.pairs.bridges[:, :, 0], dtype=torch.bool)
        mask[0, 2] = True
        after = cut_bridges(full, self.pairs.bridges, mask)
        right = SideRewards(self.judges, self.groups, self.pairs, full, self.labels)(after)[0, 1]
        self.assertNotEqual(float(right), 0)
        self.assertEqual(cuts.tolist(), [2, 1, 0, 0])
        torch.testing.assert_close(rewards, torch.tensor([right, 0., 0., 0.]))
        torch.testing.assert_close(returns, (0.9 + 0.81) * rewards)
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in self.policy.parameters()))

    def test_fully_masked_batch_has_zero_reward_and_gradient(self):
        ids = torch.full_like(self.groups, -1)
        with patch.object(self.judges[0], "predict_graph", side_effect=AssertionError), \
                patch.object(self.judges[1], "predict_graph", side_effect=AssertionError):
            loss, rewards, _, returns = isolated_path(
                self.policy, self.judges, self.pairs, self.labels, ids, sample=True, discount=0.9)
        self.assertEqual(float(loss.detach()), 0)
        self.assertEqual(rewards.abs().sum() + returns.abs().sum(), 0)
        loss.backward()
        self.assertTrue(all(p.grad is None or p.grad.abs().sum() == 0 for p in self.policy.parameters()))

    def test_side_rewards_match_individual_one_sided_graphs(self):
        batch = self.pairs
        full = assemble_pair(batch)
        score = SideRewards(self.judges, self.groups, batch, full, self.labels)
        removed = batch.bridges[:, :, 0] >= 0
        actual = score(cut_bridges(full, batch.bridges, removed))
        # 独立逐药对计算。切掉一侧全部桥边，另一侧使用从未改过的图。
        for i, (a, b, y) in enumerate(self.records):
            pair, label = collate_pairs([(self.cache[a], self.cache[b], y)])
            original = assemble_pair(pair)
            for side in (0, 1):
                judge = self.judges[self.groups[i, side]]
                bonds = original.bonds.clone()
                for x, z in pair.bridges[0]:
                    if int(x >= pair.left_lengths[0]) == side:
                        bonds[0, x, z] = bonds[0, z, x] = 0
                expected = batch_loss(judge(pair), label) - batch_loss(judge(pair, original._replace(bonds=bonds)), label)
                torch.testing.assert_close(actual[i, side], expected)
        self.assertFalse(actual.requires_grad)
        self.assertEqual(actual[3].tolist(), [0., 0.])

    def test_sampled_path_credit_and_stops(self):
        # 第一行先切 A，再切 B，再主动 STOP。其余行分别耗尽、首步 STOP、无桥。
        draws = [torch.tensor(t).view(-1, 1) for t in [[1, 1, 0, 0], [3, 0, 0, 0], [0, 0, 0, 0]]]
        full = assemble_pair(self.pairs)
        def side_gain(index, side, edge):
            mask = torch.zeros_like(self.pairs.bridges[:, :, 0], dtype=torch.bool)
            mask[index, edge] = True
            judge = self.judges[self.groups[index, side]]
            after = cut_bridges(full, self.pairs.bridges, mask)
            return (batch_loss(judge(self.pairs), self.labels, reduction="none")
                    - batch_loss(judge(self.pairs, after), self.labels, reduction="none"))[index]
        left = side_gain(0, 0, 0)
        both = left + side_gain(0, 1, 2)
        exhausted = side_gain(1, 0, 0)
        with patch("torch.multinomial", side_effect=draws):
            loss, rewards, cuts, returns = isolated_path(
                self.policy, self.judges, self.pairs, self.labels, self.groups, sample=True, discount=0.9)
        self.assertEqual(cuts.tolist(), [2, 1, 0, 0])
        torch.testing.assert_close(rewards, torch.tensor([both, exhausted, 0., 0.]))
        torch.testing.assert_close(returns, torch.tensor([left + (0.9 + 0.81) * both, exhausted, 0., 0.]))
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in self.policy.parameters()))
        self.assertTrue(all(p.grad is None for judge in self.judges for p in judge.parameters()))

    def test_cached_input_matches_greedy_graph_even_after_shuffle(self):
        rows = [r._replace(label=i) for i, r in enumerate(self.records)]
        loader = make_loader(rows, self.cache, self.settings)
        with torch.no_grad():
            self.policy.stop[-1].bias.fill_(-100)
        masks = greedy_masks(self.policy, loader, "cpu")
        self.assertEqual(masks.sum(1).tolist(), [3, 1, 3, 0])
        masks[0, 1] = False  # 同一个 CCC 在另一个药对里要保留不同位置。
        reference = cut_bridges(assemble_pair(self.pairs), self.pairs.bridges, masks)
        original = self.cache["CCC"].bond_weight.clone()
        fixed = fixed_loader(rows, self.cache, self.settings, masks, shuffle=True)
        for pairs, indices in fixed:
            graph = assemble_pair(pairs)
            width = pairs.max_atoms
            torch.testing.assert_close(graph.bonds, reference.bonds[indices, :width, :width])
            torch.testing.assert_close(graph.features, reference.features[indices, :width])
        torch.testing.assert_close(self.cache["CCC"].bond_weight, original)


class UncappedPolicyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.policy = UnifiedBridgePolicy(max_cuts=None, hidden_dim=8, ffn_dim=16)
        # 两侧桥边总数分别为 8、5、1、0，最后一行只有环内边与自环。
        self.rows = [DrugPair("CCCCC", "CCCCC", 0), DrugPair("CCCCCC", "N", 1),
                     DrugPair("CC", "O", 2), DrugPair("C1CC1", "N", 0)]
        cache = {s: molecule_graph(s).to_edges() for row in self.rows for s in row[:2]}
        loader = make_loader(self.rows, cache, dict(batch_size=4, num_workers=0))
        self.dataset = loader.dataset
        self.pairs, self.labels = next(iter(loader))
        self.full = assemble_pair(self.pairs)

    @torch.no_grad()
    def test_greedy_stops_at_three_quarters_of_each_pairs_bridges(self):
        # 边得分恒为 0，STOP 得分为 t/M - 0.75，并列时选 STOP。
        for param in self.policy.parameters():
            param.zero_()
        self.policy.stop[0].weight[0, -1] = 1
        self.policy.stop[-1].weight[0, 0] = 1
        self.policy.stop[-1].bias.fill_(-0.75)
        path = self.policy(self.pairs, self.full)
        self.assertEqual(path.removed.sum(1).tolist(), [6, 4, 1, 0])
        self.assertTrue(torch.isfinite(path.log_prob).all())
        self.assertEqual(path.log_prob[-1].item(), 0.)
        torch.testing.assert_close(path.graph.bonds[-1], self.full.bonds[-1])

        self.policy.stop[-1].bias.fill_(-2)
        path = self.policy(self.pairs, self.full)
        torch.testing.assert_close(path.removed, self.pairs.bridges[:, :, 0] >= 0)
        torch.testing.assert_close(path.graph.bonds.diagonal(dim1=1, dim2=2),
                                   self.full.bonds.diagonal(dim1=1, dim2=2))
        self.policy.stop[-1].bias.fill_(1)
        self.assertFalse(self.policy(self.pairs, self.full).removed.any())

    def test_long_sampled_paths_match_direct_scoring_and_gradients(self):
        judges = [tiny_predictor().eval().requires_grad_(False) for _ in range(2)]
        groups = torch.tensor([[0, 1]] * 4)
        # 第一行删 5 条再主动停，第二行删光，第三行立即停，第四行无桥。
        draws = [torch.tensor([[i], [i], [0], [0]]) for i in [1, 2, 3, 4, 5, 0]]
        def run():
            with patch("torch.multinomial", side_effect=draws) as sample:
                result = isolated_path(self.policy, judges, self.pairs, self.labels, groups, sample=True, discount=0.9)
                grads = torch.autograd.grad(result[0], tuple(self.policy.parameters()))
                self.assertEqual(sample.call_count, 6)
            self.assertEqual(result[2].tolist(), [5, 5, 0, 0])
            self.assertTrue(any(g.abs().sum() > 0 for g in grads))
            return result, grads

        actual = run()
        with patch("method.policy.checkpoint", side_effect=lambda fn, *args, **kwargs: fn(*args)):
            direct = run()
        torch.testing.assert_close(actual, direct, rtol=0, atol=0)

    def test_stop_rates_exclude_pairs_without_bridges(self):
        def stats(rows, selections):
            with TemporaryDirectory() as tmp:
                return describe_cuts(rows, selections, Path(tmp) / "cuts.jsonl", uncapped=True)

        selected = [edges[:k].tolist() for edges, k in zip(self.pairs.bridges, [4, 5, 0, 0])]
        result = stats(self.dataset, selected)
        self.assertEqual(result["mean_cuts_per_pair"], 9 / 4)
        self.assertEqual(result["over_four_cuts_rate"], 1 / 4)
        self.assertEqual(result["voluntary_stop_rate_if_eligible"], 2 / 3)
        self.assertEqual(result["all_bridges_cut_rate_if_eligible"], 1 / 3)
        self.assertEqual(result["immediate_stop_rate_if_eligible"], 1 / 3)
        no_bridge = make_loader(self.rows[-1:], self.dataset.molecule_cache, dict(batch_size=1, num_workers=0))
        pairs, _ = next(iter(no_bridge))
        self.assertEqual(list(self.policy.steps(pairs, assemble_pair(pairs), sample=True)), [])
        result = stats(no_bridge.dataset, [[]])
        self.assertIsNone(result["voluntary_stop_rate_if_eligible"])
        self.assertIsNone(result["all_bridges_cut_rate_if_eligible"])


class ThreeStageTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        folder = self.root / "data/Deng/0"
        folder.mkdir(parents=True)
        self.rows = {}
        drugs = ["CCC", "CNO", "CC", "C", "CO", "O", "CCO", "CN", "N", "C1CC1"]
        for name, jump in (("train", 1), ("val", 2), ("test", 3)):
            rows = [DrugPair(a, drugs[(i + jump) % len(drugs)], i % 3) for i, a in enumerate(drugs)]
            if name == "val":
                rows.append(DrugPair("CCN", "O", 2))
            self.rows[name] = rows
            with (folder / f"{name}.csv").open("w") as stream:
                w = csv.writer(stream)
                w.writerow(DrugPair._fields)
                w.writerows(rows)
        self.cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yml").read_text())
        self.cfg["datasets"]["Deng"]["num_classes"] = 3
        self.cfg["model"].update(hidden_dim=8, ffn_dim=16, classifier_dim=8)
        self.cfg["training"].update(epochs=2, warmup_epochs=0, batch_size=4)
        self.cfg["policy"]["model"].update(hidden_dim=8, ffn_dim=16)

    def run_training(self):
        with redirect_stdout(StringIO()):
            train(self.cfg, "Deng", [0], self.root / "data", self.root / "runs", "cpu")
        fold, = (self.root / "runs").glob("*/fold-0")
        return fold

    def test_stage_boundaries_selection_and_replay(self):
        strategy = self.cfg["policy"]
        self.assertEqual((strategy["objective"], strategy["reward_groups"], strategy["sample_for_predictor"]),
                         ("isolated_reinforce", 5, False))
        seen, initial, policies = [], [], []
        def predictor_epoch(model, loader, *args, **kwargs):
            if hasattr(loader.dataset, "records"):
                seen.append(loader.dataset.records)
            else:
                self.assertEqual(len(policies), 2)
            self.assertIsNone(kwargs.get("policy"))
            initial.append(deepcopy(model.state_dict()))
            return train_epoch(model, loader, *args, **kwargs)

        def policy_epoch(policy, judges, loader, device, strategy, clip_norm, optimizer=None):
            self.assertEqual(len(seen), 10)
            self.assertTrue(all(not j.training and not any(p.requires_grad for p in j.parameters()) for j in judges))
            result = isolated_epoch(policy, judges, loader, device, strategy, clip_norm, optimizer)
            if optimizer is not None:
                return result
            policies.append(deepcopy(policy.state_dict()))
            return [-0.1 * len(policies), 2., 10. * len(policies), 1.]  # 最终收益和折扣收益的排名相反。

        with patch("method.train.train_epoch", side_effect=predictor_epoch), \
                patch("method.train.isolated_epoch", side_effect=policy_epoch), \
                patch("method.train.greedy_masks", wraps=greedy_masks) as generate:
            fold = self.run_training()
        self.assertEqual(generate.call_count, 3)
        groups = json.loads((fold / "drug_groups.json").read_text())
        stats = json.loads((fold / "reward_mask.json").read_text())
        labels = [{r.label for r in seen[2 * k]} for k in range(5)]
        for name in ("train", "val"):
            masked = [sum(y not in labels[groups[d]] for d in (a, b)) for a, b, y in self.rows[name]]
            self.assertEqual(stats[name], {"masked_sides": sum(masked), "both_masked_pairs": masked.count(2)})
        for k in range(5):
            self.assertEqual(seen[k * 2], exclude_group(self.rows["train"], groups, k))
            subset = json.loads((fold / f"reward-{k}/split_info.json").read_text())
            self.assertEqual(subset["missing_train_labels"], sorted({0, 1, 2} - labels[k]))
            self.assertEqual(subset["val"], len(exclude_group(self.rows["val"], groups, k)))
            self.assertTrue((fold / f"reward-{k}/best.pt").is_file())
        self.assertEqual(len(initial), 12)
        torch.testing.assert_close(initial[-2], initial[0], atol=0, rtol=0)  # 第三阶段重新初始化。
        self.assertIsNotNone(json.loads((fold / "test_controls.json").read_text())["random"])
        saved = torch.load(fold / "best.pt", weights_only=True)
        self.assertEqual(saved["policy_epoch"], 1)
        self.assertEqual(saved["val_reward"], -0.1)
        torch.testing.assert_close(saved["policy_weights"], policies[0], atol=0, rtol=0)
        for dest in [fold, *(fold / f"reward-{k}" for k in range(5))]:
            with (dest / "history.csv").open() as stream:
                best = max(csv.DictReader(stream), key=lambda row: float(row["val_macro_f1"]))
            self.assertEqual(int(best["epoch"]), torch.load(dest / "best.pt", weights_only=True)["epoch"])
        with redirect_stdout(StringIO()):
            evaluate_checkpoint(fold / "best.pt", self.root / "data", "cpu")
        replay, = fold.glob("eval-*")
        for output in ("test_cuts.jsonl", "test_controls.json", "test_predictions.csv", "metrics.json"):
            self.assertEqual((fold / output).read_bytes(), (replay / output).read_bytes())

    def test_validation_only_skips_test_masks_and_reports(self):
        self.cfg["validation_only"] = True
        fold = self.run_training()
        self.assertEqual(set(torch.load(fold / "fixed_cuts.pt", weights_only=True)), {"train", "val"})
        self.assertFalse(list(fold.glob("test_*")))
        self.assertTrue((fold / "best.pt").exists())

    def test_invalid_stage_settings(self):
        for key, value in [("mode", "sequential"), ("sample_for_predictor", True),
                           ("reward_groups", 1), ("pretrain_epochs", 1), ("discount", 2)]:
            with self.subTest(key=key), patch.dict(self.cfg["policy"], {key: value}), self.assertRaises(ValueError):
                self.run_training()
        self.assertFalse((self.root / "runs").exists())

    def run_steps(self, steps, **options):
        config = deepcopy(self.cfg)
        config["stages"] = {"train": steps, **options}
        root = self.root / "runs"
        before = set(root.glob("*/fold-0"))
        with redirect_stdout(StringIO()):
            train(config, "Deng", [0], self.root / "data", root, "cpu", config_dir=self.root)
        fold, = set(root.glob("*/fold-0")) - before
        return fold

    def test_separate_stages_match_end_to_end(self):
        reference = self.run_steps([1, 2, 3])
        first = self.run_steps([1])
        self.assertFalse((first / "policy.pt").exists())
        self.assertFalse((first / "best.pt").exists())
        with patch("method.train.fit_predictor", side_effect=AssertionError("不能重训预测器")):
            second = self.run_steps([2], reward={"checkpoint_dir": str(first)})
        self.assertFalse((second / "best.pt").exists())
        self.assertFalse((second / "fixed_cuts.pt").exists())
        for name in ("reward_mask.json", "policy_history.csv"):
            self.assertEqual((second / name).read_bytes(), (reference / name).read_bytes())
        first.rename(self.root / "hidden")
        with patch("method.train.fit_isolated_policy", side_effect=AssertionError("不能重训策略")):
            third = self.run_steps([3], policy={"checkpoint": str(second / "policy.pt")})
        self.assertFalse((third / "drug_groups.json").exists())
        for name in ("history.csv", "test_predictions.csv", "test_cuts.jsonl", "test_controls.json", "metrics.json"):
            self.assertEqual((third / name).read_bytes(), (reference / name).read_bytes())
        split = torch.load(third / "best.pt", weights_only=True)
        full = torch.load(reference / "best.pt", weights_only=True)
        for name in ("weights", "policy_weights"):
            torch.testing.assert_close(split.pop(name), full.pop(name), rtol=0, atol=0)
        self.assertEqual(split, full)
        torch.testing.assert_close(torch.load(third / "fixed_cuts.pt", weights_only=True),
                                   torch.load(reference / "fixed_cuts.pt", weights_only=True), rtol=0, atol=0)

        # 仅给出第三阶段权重和测试集，不能依赖训练、验证数据或前两阶段的文件。
        for name in ("train", "val"):
            (self.root / f"data/Deng/0/{name}.csv").unlink()
        (second / "policy.pt").unlink()
        result = self.run_steps([], predictor={"checkpoint": str((third / "best.pt").relative_to(self.root))})
        self.assertEqual((result / "test_predictions.csv").read_bytes(), (third / "test_predictions.csv").read_bytes())
        self.assertFalse((result / "history.csv").exists())

    def test_uncapped_reuses_reward_group_and_replays_from_predictor(self):
        first = self.run_steps([1])
        self.cfg["policy"]["model"]["max_cuts"] = None
        second = self.run_steps([2], reward={"checkpoint_dir": str(first)}, policy={"lr": 0.0005})
        cfg = yaml.safe_load((second.parent / "config.yml").read_text())
        self.assertIsNone(cfg["policy"]["model"]["max_cuts"])
        self.assertEqual(cfg["stages"]["policy"]["lr"], 0.0005)
        third = self.run_steps([3], policy={"checkpoint": str(second / "policy.pt")})
        saved = torch.load(third / "best.pt", weights_only=True)
        self.assertIsNone(saved["policy_args"]["max_cuts"])
        report = json.loads((third / "test_controls.json").read_text())
        self.assertIn("voluntary_stop_rate_if_eligible", report["diagnostics"])
        replay = self.run_steps([], predictor={"checkpoint": str(third / "best.pt")})
        for name in ("test_controls.json", "test_cuts.jsonl", "test_predictions.csv", "metrics.json"):
            self.assertEqual((third / name).read_bytes(), (replay / name).read_bytes())

    def test_rloo_stage2_reuses_rewards_and_stage3_replays(self):
        first = self.run_steps([1])
        strategy = self.cfg["policy"]
        self.assertEqual(strategy["estimator"], "discounted")
        strategy.update(estimator="rloo", lr=0.0005)
        strategy["model"]["max_cuts"] = None
        self.assertEqual(strategy.pop("rloo_k"), 16)
        for k in (16, 3):
            if k == 3:
                strategy["rloo_k"] = k
            with patch("method.train.isolated_path", side_effect=AssertionError("RLOO 不计算中间奖励")):
                second = self.run_steps([2], reward={"checkpoint_dir": str(first)})
            cfg = yaml.safe_load((second.parent / "config.yml").read_text())
            self.assertEqual(cfg["policy"]["rloo_k"], k)
            self.assertIsNone(cfg["policy"]["discount"])
            self.assertEqual(cfg["stages"]["policy"]["lr"], 0.0005)
            with (second / "policy_history.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2)
            for row in rows:
                self.assertNotIn("sample_return", row)
                self.assertTrue(1 <= float(row["sample_unique_graphs"]) <= k)
                self.assertTrue(0 <= float(row["sample_advantage_rate"]) <= 1)
                self.assertGreaterEqual(float(row["sample_reward_std"]), 0)
                self.assertTrue(0 <= float(row["val_stop_rate_if_eligible"]) <= 1)
            best = max(rows, key=lambda row: float(row["val_reward"]))
            saved = torch.load(second / "policy.pt", weights_only=True)
            self.assertEqual(saved["policy_epoch"], int(best["epoch"]))
            self.assertEqual(saved["val_reward"], float(best["val_reward"]))
            self.assertEqual((saved["policy_estimator"], saved["rloo_k"]), ("rloo", k))
            self.assertFalse(list(second.glob("test_*")))
        first.rename(self.root / "hidden-rewards")
        third = self.run_steps([3], policy={"checkpoint": str(second / "policy.pt")})
        replay = self.run_steps([], predictor={"checkpoint": str(third / "best.pt")})
        for name in ("test_predictions.csv", "test_cuts.jsonl", "test_controls.json", "metrics.json"):
            self.assertEqual((third / name).read_bytes(), (replay / name).read_bytes())

    def test_invalid_rloo_settings_before_training(self):
        policy = self.cfg["policy"]
        policy["estimator"] = "rloo"
        with self.assertRaisesRegex(ValueError, "max_cuts"):
            self.run_training()
        policy["model"]["max_cuts"] = None
        for k in (1, 0, -2, 2.5, True, None):
            with self.subTest(k=k), patch.dict(policy, rloo_k=k), self.assertRaisesRegex(ValueError, "rloo_k"):
                self.run_training()
        with patch.dict(policy, estimator="other"), self.assertRaisesRegex(ValueError, "estimator"):
            self.run_training()
        self.assertFalse((self.root / "runs").exists())

    def test_shared_directory_and_incomplete_groups(self):
        reward = {"checkpoint_dir": "shared"}
        first = self.run_steps([1], reward={**reward, "groups": [0]})
        root = self.root / "shared"
        self.assertEqual(len(list(root.glob("reward-*"))), 1)
        original = (root / "reward-0/best.pt").read_bytes()
        self.assertFalse((first / "policy.pt").exists())
        with self.assertRaises(FileExistsError):
            self.run_steps([1], reward={**reward, "groups": [0]})
        with self.assertRaisesRegex(FileNotFoundError, "reward-1"):
            self.run_steps([2], reward=reward)
        with self.assertRaisesRegex(ValueError, "training"):
            self.run_steps([1], reward={**reward, "groups": [1], "lr": 0.1})
        with patch("method.stages.drug_groups", side_effect=AssertionError("不能重新分组")):
            self.run_steps([1], reward={**reward, "groups": [1, 2, 3, 4]})
            combined = self.run_steps([2, 3], reward=reward)
        self.assertEqual((root / "reward-0/best.pt").read_bytes(), original)
        self.assertTrue((combined / "best.pt").exists())
        self.assertFalse((combined / "reward-0").exists())
        (root / "reward-1/best.pt").write_bytes(original)
        with self.assertRaisesRegex(ValueError, "checkpoint_sha256"):
            self.run_steps([2], reward=reward)
        (root / "drug_groups.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "groups_sha256"):
            self.run_steps([2], reward=reward)

    def test_checkpoints_cannot_cross_splits(self):
        first = self.run_steps([1, 2])
        self.assertFalse((first / "best.pt").exists())
        with (self.root / "data/Deng/0/train.csv").open("a") as stream:
            stream.write("N,CO,1\n")
        with self.assertRaisesRegex(ValueError, "training_hashes"):
            self.run_steps([2], reward={"checkpoint_dir": str(first)})
        with self.assertRaisesRegex(ValueError, "training_hashes"):
            self.run_steps([3], policy={"checkpoint": str(first / "policy.pt")})

    def test_stage_overrides_are_used_and_saved(self):
        options = dict(reward={"lr": 0.003, "epochs": 1, "batch_size": 2},
                       policy={"lr": 0.007, "epochs": 2, "batch_size": 3},
                       predictor={"lr": 0.009, "epochs": 3, "batch_size": 5})
        batches = []
        def watch(net, loader, *args, **kwargs):
            batches.append(loader.batch_size)
            return train_epoch(net, loader, *args, **kwargs)

        with patch("method.train.train_epoch", side_effect=watch), \
                patch("method.train.isolated_epoch", wraps=isolated_epoch) as policy_epoch:
            output = self.run_steps([1, 2, 3], **options)
        self.assertEqual(batches, [2] * 5 + [5] * 3)
        self.assertTrue(all(c.args[2].batch_size == 3 for c in policy_epoch.call_args_list))
        effective = yaml.safe_load((output.parent / "config.yml").read_text())["stages"]
        for name, path in zip(options, ("reward-0/history.csv", "policy_history.csv", "history.csv")):
            with (output / path).open() as f:
                history = list(csv.DictReader(f))
            self.assertEqual(float(history[0]["lr"]), options[name]["lr"])
            self.assertEqual(len(history), options[name]["epochs"])
            for k, v in options[name].items():
                self.assertEqual(effective[name][k], v)

    def test_invalid_dependencies_before_run_creation(self):
        for steps, changes in [([2], {}), ([2, 3], {}), ([3], {}), ([], {}), ([2, 1], {}),
                               ([1], {"reward": {"groups": [1, 1]}}), ([1], {"reward": {"groups": [5]}}),
                               ([1, 2], {"reward": {"groups": [0]}}), ([1], {"reward": {"lr": -1}}),
                               ([1, 2], {"policy": {"batch_size": 0}}), ([1, 2, 3], {"predictor": {"epochs": 0}})]:
            with self.subTest(steps=steps, changes=changes), self.assertRaises(ValueError):
                self.run_steps(steps, **changes)
        self.assertFalse((self.root / "runs").exists())

    def test_cli_overrides_and_fold_template(self):
        config = self.root / "in.yml"
        self.cfg.update(data_root="data", output_root="runs")
        self.cfg["stages"]["reward"]["checkpoint_dir"] = "shared/fold-{fold}"
        config.write_text(yaml.safe_dump(self.cfg))
        command = ["main.py", "--config", str(config), "--device", "cpu", "--fold", "0",
                   "--stages", "1", "--reward-groups", "3"]
        with patch.object(sys, "argv", command), redirect_stdout(StringIO()):
            main()
        self.assertTrue((self.root / "shared/fold-0/reward-3/best.pt").is_file())
        path, = (self.root / "runs").glob("*/config.yml")
        stages = yaml.safe_load(path.read_text())["stages"]
        self.assertEqual(stages["train"], [1])
        self.assertEqual(stages["reward"]["groups"], [3])
        self.assertEqual(stages["policy"]["lr"], self.cfg["policy"]["lr"])
        self.assertEqual(stages["reward"]["epochs"], self.cfg["training"]["epochs"])
        self.assertFalse(list(path.parent.rglob("policy.pt")))
