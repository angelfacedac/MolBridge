"""用逐条筛选药对的朴素方法，独立核对 /10 的分组优化。"""

import random
import unittest
from itertools import combinations

from method.data import DrugPair
from method.isolated_reward import drug_groups, exclude_group
from method.reward_groups import optimize_groups


def quality(rows, groups, count):
    kept = [exclude_group(rows, groups, k) for k in range(count)]
    seen = [{r.label for r in subset} for subset in kept]
    labels = {r.label for r in rows}
    missed = [sum(y not in seen[groups[d]] for d in (a, b)) for a, b, y in rows]
    sizes = list(map(len, kept))
    return sum(len(labels - s) for s in seen), missed.count(2), sum(missed), max(sizes) - min(sizes)


def reference_groups(rows, drugs, count):
    groups = {drug: i % count for i, drug in enumerate(drugs)}
    while True:
        best, chosen = quality(rows, groups, count), None
        for g, h in combinations(range(count), 2):
            for a in drugs:
                if groups[a] != g:
                    continue
                for b in drugs:
                    if groups[b] != h:
                        continue
                    trial = {**groups, a: h, b: g}
                    score = quality(rows, trial, count)
                    if score < best:
                        best, chosen = score, trial
        if chosen is None:
            return groups
        groups = chosen


class RewardGroupTests(unittest.TestCase):
    def test_swaps_match_exhaustive_recount(self):
        # 覆盖重复记录、反向药对、相同药物和稀疏标签编号。
        drugs = list("ABCDEFGHIJK")
        for seed in range(12):
            rng = random.Random(seed)
            rows = [DrugPair(a, rng.choice(drugs), rng.choice([0, 2, 5])) for a in drugs]
            rows += [DrugPair("A", "B", 2), DrugPair("B", "A", 0), DrugPair("D", "D", 5), rows[0]]
            count = 2 + seed % 4
            with self.subTest(seed=seed):
                self.assertEqual(optimize_groups(rows, drugs, count), reference_groups(rows, drugs, count))

    def test_avoidable_and_unavoidable_gaps(self):
        # 初始组为 AD、BE、CF。标签 0 都含 A，隔离 A 时必然缺失。
        # 标签 1 的两个药对都含 AD 组的药物，交换后可以覆盖。
        drugs = list("ABCDEF")
        rows = [DrugPair("A", "B", 0), DrugPair("A", "C", 0),
                DrugPair("A", "E", 1), DrugPair("D", "F", 1)]
        initial = {d: i % 3 for i, d in enumerate(drugs)}
        self.assertEqual(quality(rows, initial, 3)[0], 2)
        groups = optimize_groups(rows, drugs, 3)
        self.assertEqual(quality(rows, groups, 3)[:3], (1, 0, 2))
        self.assertEqual([list(groups.values()).count(k) for k in range(3)], [2, 2, 2])

    def test_only_training_records_affect_training_groups(self):
        rows = [DrugPair(a, b, i % 2) for i, (a, b) in enumerate(zip("ABCDEF", "BCDEFA"))]
        base = drug_groups(rows, [], 42, 3)
        extra = drug_groups(rows[::-1], [DrugPair("X", "B", 55), DrugPair("E", "Z", 7)], 42, 3)
        self.assertEqual(base, {d: extra[d] for d in base})
        self.assertEqual(set(extra) - base.keys(), {"X", "Z"})
