import csv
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
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

import select_patterns
from method.patterns import rollout
from method.patterns.data import reward_split
from method.patterns.model import PatternReward
from method.patterns.selection import Candidates, Molecule, PatternPolicy
from method.patterns.selection_training import SelectionTask, selection_metrics
from method.patterns.structures import substructures
from method.stages import sha256


class SelectionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.left = Molecule("CCOCC", "cpu")
        self.pair = Candidates(self.left, Molecule("N", "cpu"))
        self.policy = PatternPolicy()
        self.reward = PatternReward([8, 4], 0.0).eval().requires_grad_(False)
        self.prior = torch.arange(1, 66, dtype=torch.float64).log_softmax(0)
        self.selected = torch.zeros((1, 4), dtype=torch.bool)

    def test_regions_union_all_hits_and_original_order(self):
        mol = self.left
        self.assertEqual(set(mol.keys), substructures("CCOCC"))
        self.assertEqual(mol.atoms[mol.keys.index("[C+0]-[C+0]")], [0, 1, 3, 4])
        other = Molecule("O(CC)CC", "cpu")
        self.assertEqual(other.atoms[other.keys.index("[O+0]")], [0])
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
        expected = gen.GetCountFingerprintAsNumPy(Chem.MolFromSmiles("O(CC)CC"))
        np.testing.assert_array_equal(other.total, expected)
        used = torch.tensor([[0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0]], dtype=torch.bool)
        inside, outside = mol.regions(used)
        torch.testing.assert_close(inside + outside, mol.total.expand(3, -1))
        self.assertEqual(inside[0].sum(), 0)
        torch.testing.assert_close(outside[1], mol.centers[2])
        torch.testing.assert_close(inside[2], mol.total)

    def test_factorization_matches_literal_concat_and_action_mask(self):
        pair = Candidates(self.left, self.left)
        self.assertEqual(pair.size, 16)
        fps = pair.fingerprints(torch.arange(16))
        torch.testing.assert_close(fps[1], fps[4].flip(0))
        h = self.policy.pattern(fps)
        torch.testing.assert_close(self.policy.encode(pair), h)
        selected = torch.zeros((2, 16), dtype=torch.bool)
        selected[0, [0, 5]] = True
        selected[1, [1, 4]] = True
        state = pair.state(selected, h)
        torch.testing.assert_close(state[0, :8192], state[1, :8192])
        torch.testing.assert_close(state[0, 8192:], h[0] + h[5])
        self.assertFalse(torch.allclose(state[0, 8192:], state[1, 8192:]))
        u = self.policy.state(state)
        inputs = torch.cat([u[:, None].expand(-1, 16, -1), h.expand(2, -1, -1)], 2)
        expected = self.policy.score(inputs).squeeze(-1).masked_fill(selected, -torch.inf)
        actual = self.policy(pair, h, selected)
        torch.testing.assert_close(actual[:, 1:], expected)
        self.assertEqual(actual[:, 0].tolist(), [0., 0.])

    def test_greedy_stop_at_zero_and_no_step_cap(self):
        with torch.no_grad():
            for param in self.policy.parameters():
                param.zero_()
        order, first, scores = rollout.predict(self.policy, self.reward, self.pair, self.prior)
        self.assertEqual((order, first), ([], None))
        torch.testing.assert_close(scores, self.prior)
        with torch.no_grad():
            self.policy.score[-1].bias.fill_(10.)
        order, first, scores = rollout.predict(self.policy, self.reward, self.pair, self.prior)
        self.assertEqual(order, [0, 1, 2, 3])
        logp = self.reward(self.pair.fingerprints(torch.arange(4))).double().log_softmax(1)
        torch.testing.assert_close(scores, logp.sum(0) - 3 * self.prior)
        self.assertEqual(first, logp[0].argmax())

    def test_counterfactual_returns_reuse_main_and_continue_once(self):
        h = self.policy.encode(self.pair)
        self.selected[0, 0] = True
        final = self.selected.clone()
        final[0, [1, 2]] = True
        evidence = torch.randn(4, 65, dtype=torch.float64)

        def finish(policy, pair, embeddings, branches, keys):
            self.assertEqual(branches.tolist(), [[1, 0, 1, 0], [1, 0, 0, 1]])
            branches[0, 3] = True

        with patch.object(rollout, "complete", side_effect=finish) as mock:
            returns = rollout.action_returns(self.policy, self.pair, h, self.selected, 1, final,
                                             self.prior, evidence, 2, 0.05, self.policy.action_keys(h))
        mock.assert_called_once()

        def value(*ids):
            return (self.prior + evidence[list(ids)].sum(0)).log_softmax(0)[2]

        expected = torch.tensor([0., 0., value(0, 1, 2) - value(0) - .1,
                                 value(0, 2, 3) - value(0) - .1, value(0, 3) - value(0) - .05])
        torch.testing.assert_close(returns, expected)
        self.assertEqual(self.selected.tolist(), [[1, 0, 0, 0]])

    def test_parallel_branches_stop_independently(self):
        h = self.policy.encode(self.pair)
        selected = torch.eye(4, dtype=torch.bool)[:3].clone()
        # 三行分别立即停止、选择 0 后停止、选择 1 和 3 后停止。
        choices = [torch.tensor(x)[:, None] for x in ([0, 1, 2], [0, 4], [0])]
        with patch("torch.multinomial", side_effect=choices):
            rollout.complete(self.policy, self.pair, h, selected, self.policy.action_keys(h))
        self.assertEqual(selected.tolist(), [[1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 1]])

    def test_first_stop_can_still_update_policy(self):
        with patch.object(rollout, "path", return_value=[]):
            gain, count = rollout.accumulate(self.policy, self.reward, self.pair, self.prior, 0, .05, 1)
        self.assertEqual(count, 0)
        self.assertAlmostEqual(gain.item(), 0)
        for module in (self.policy.pattern, self.policy.state, self.policy.score):
            self.assertGreater(module[-1].weight.grad.norm().item(), 0)
        self.assertTrue(all(p.grad is None for p in self.reward.parameters()))

    def test_all_steps_gradient_matches_direct_expected_return(self):
        # 主路径选 0、2 后停止。其余动作强制选中后立即停止。
        with patch.object(rollout, "path", return_value=[0, 2]), patch.object(rollout, "complete"):
            rollout.accumulate(self.policy, self.reward, self.pair, self.prior, 3, .05, 2)
        actual = [p.grad.clone() for p in self.policy.parameters()]
        self.policy.zero_grad()
        fps = self.pair.fingerprints(torch.arange(4))
        h = self.policy.pattern(fps)
        evidence = self.reward(fps).double().log_softmax(1) - self.prior

        def utility(ids):
            return (self.prior + evidence[ids].sum(0)).log_softmax(0)[3] - .05 * len(ids)

        objective = 0
        for chosen, action in [([], 0), ([0], 2), ([0, 2], None)]:
            mask = self.selected.clone()
            mask[0, chosen] = True
            pi = self.policy(self.pair, h, mask)[0].double().softmax(0)
            for i in range(4):
                if i not in chosen:
                    end = [0, 2] if i == action else [*chosen, i]
                    objective -= pi[i + 1] * (utility(end) - utility(chosen)) / 2
        objective.backward()
        for expected, param in zip(actual, self.policy.parameters(), strict=True):
            torch.testing.assert_close(param.grad, expected, atol=2e-6, rtol=1e-5)

    def test_expected_sampled_gradient_includes_stop_with_its_true_mass(self):
        logits = torch.tensor([[0., .1, -1., 2.]], dtype=torch.float64, requires_grad=True)
        returns = torch.tensor([0., -1., .4, 1.3], dtype=torch.float64)
        exact = rollout.policy_loss(logits, returns)
        expected, = torch.autograd.grad(exact, logits)
        q = logits.detach()[0, 1:].softmax(0)
        # 穷举有放回抽两次的 3×3 种可能，包括重复抽中同一个模式。
        average = 0
        for i in range(3):
            for j in range(3):
                ids = torch.tensor([i, j])
                loss = rollout.sampled_loss(logits, ids, returns[ids + 1])
                average += q[i] * q[j] * loss
        actual, = torch.autograd.grad(average, logits)
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        self.assertNotEqual(actual[0, 0], 0)

    def test_sampled_continuations_and_first_stop(self):
        # 首步 STOP 时，两个模式仍然参与优势估计。
        with patch.object(rollout, "path", return_value=[]), patch.object(rollout, "complete") as finish:
            gain, count = rollout.accumulate(self.policy, self.reward, self.pair, self.prior, 0, .05, 1,
                                             samples=2)
        self.assertEqual((gain.item(), count), (0, 0))
        self.assertEqual(finish.call_args.args[3].sum(1).tolist(), [1, 1])
        self.assertGreater(self.policy.score[-1].bias.grad.abs().item(), 0)
        # 主路径继续时只补采 K-1 个动作，主路径终点直接复用。
        with patch.object(rollout, "path", return_value=[0, 1]), patch.object(rollout, "complete") as finish:
            gain, count = rollout.accumulate(self.policy, self.reward, self.pair, self.prior, 0, .05, 1,
                                             samples=2)
        self.assertEqual(count, 2)
        self.assertEqual(len(finish.call_args_list[0].args[3]), 1)
        logp = self.reward(self.pair.fingerprints(torch.tensor([0, 1]))).double().log_softmax(1)
        end = (logp.sum(0) - self.prior).log_softmax(0)
        torch.testing.assert_close(gain, end[0] - self.prior[0] - .1)

    def test_stop_probability_with_and_without_count_correction(self):
        with torch.no_grad():
            for param in self.policy.parameters():
                param.zero_()
        h = self.policy.encode(self.pair)
        masks = torch.tensor([[0, 0, 0, 0], [1, 0, 1, 0], [1, 1, 1, 1]], dtype=torch.bool)
        raw = self.policy(self.pair, h, masks).softmax(1)
        torch.testing.assert_close(raw[:, 0], torch.tensor([.2, 1 / 3, 1.]))
        self.policy.normalize_candidates = True
        corrected = self.policy(self.pair, h, masks).softmax(1)
        torch.testing.assert_close(corrected[:, 0], torch.tensor([.5, .5, 1.]))
        self.assertEqual(corrected[:, 1:][masks].sum(), 0)

    def test_empty_and_nonempty_metrics_have_separate_denominators(self):
        stats = selection_metrics(torch.tensor([1, 1, 2, 3, 4]), torch.tensor([1, 2, 2, 1, 4]),
                                  torch.tensor([-1, -1, 0, 3, 4]), torch.tensor([0, 0, 2, 3, 4]))
        self.assertEqual(stats["empty_rate"], .4)
        self.assertEqual(stats["empty_accuracy"], .5)
        self.assertEqual(stats["first_accuracy"], 2 / 3)
        self.assertEqual(stats["nonempty_accuracy"], 2 / 3)
        self.assertEqual((stats["corrected"], stats["regressed"]), (1, 1))
        self.assertEqual(stats["four_plus_rate"], .2)


class SelectionRunTests(unittest.TestCase):
    def test_training_and_checkpoint_evaluation(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            data = root / "Deng" / "0"
            data.mkdir(parents=True)
            header = "smile_1,smile_2,label\n"
            rows = [f"{'C' * (i // 25 + 1)}O,{'C' * (i % 25 + 1)}N,{i % 65}\n" for i in range(325)]
            rows.append("CCOCC,N,0\n")
            (data / "train.csv").write_text(header + "".join(rows))
            (data / "val.csv").write_text(header + "CCOCC,Cl,0\nN,O,1\nC,O,2\n")
            # 训练阶段不存在 Test 文件。
            records, train, meta, source = reward_split(root)
            model = {"hidden_dims": [8, 4], "dropout": 0.0}
            reward_path = root / "reward.pt"
            torch.save(dict(config={"model": model}, model=PatternReward(**model).state_dict(),
                            source=source, epoch=6), reward_path)
            config = dict(device="cpu", data_root=folder, output_root="out",
                          reward_checkpoint=str(reward_path), reward_sha256=sha256(reward_path),
                          normalize_candidates=False, training={"cost": .05, "seed": 42, "samples": 2})
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                SelectionTask(dict(config, reward_sha256="bad"))
            task = SelectionTask(config)
            self.assertEqual(len(task.records), len(train) + len(meta))
            prior = np.bincount([records[i].label for i in train]) / len(train)
            np.testing.assert_allclose(task.log_prior.exp(), prior)
            self.assertFalse(task.reward.training)
            self.assertTrue(all(not p.requires_grad for p in task.reward.parameters()))
            cfg = root / "config.yml"
            cfg.write_text(yaml.safe_dump(config))
            args = ["--config", str(cfg)]
            select_patterns.main([*args, "--lr", "0.0001", "--batch-size", "128", "--epochs", "1"])
            run, = (root / "out").iterdir()
            saved = yaml.safe_load((run / "config.yml").read_text())
            self.assertEqual(saved["training"]["batch_size"], 128)
            self.assertEqual(saved["training"]["lr"], .0001)
            self.assertEqual(len(list(run.glob("*.pt"))), 1)
            checkpoint = run / "best.pt"
            best = torch.load(checkpoint, weights_only=True, map_location="cpu")
            self.assertEqual(best["val"], json.loads((run / "metrics.json").read_text()))
            self.assertEqual(best["source"]["policy_train"], len(rows))
            self.assertEqual(len((run / "patterns.jsonl").read_text().splitlines()), 3)
            with (run / "history.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 1)
            (data / "test.csv").write_bytes((data / "val.csv").read_bytes())
            select_patterns.main([*args, "--evaluate", str(checkpoint), "--split", "test"])
            replay, = [p for p in (root / "out").iterdir() if p != run]
            for name in ("metrics.json", "predictions.csv", "patterns.jsonl"):
                self.assertEqual((replay / name).read_bytes(), (run / name).read_bytes())
            self.assertEqual(json.loads((replay / "run.json").read_text())["split"], "test")
