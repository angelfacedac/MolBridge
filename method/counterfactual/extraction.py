"""OPT-004/17 一对起始片段，随后在两侧相邻片段与 STOP 之间贪心选择。"""

import json
import random
from functools import lru_cache
from itertools import product

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data import collate_pairs
from .fragments import Fragments, MAX_EXPANSIONS


# 固定的 16 维 WL 投影。两个 BRICS 环境各 16 维，原始单键/双键两维。
DIM = 16
BOND_DIM = 16 + 16 + 2
HEADS = (2 * DIM, 5 * DIM + BOND_DIM, 2 * DIM)  # 起点、扩展、停止
PARAMETERS = sum(HEADS)


def bond_features(rules, device):
    values = torch.zeros(max(len(rules), 1), BOND_DIM)
    for i, (a, b, bond) in enumerate(rules):
        values[i, [a - 1, 16 + b - 1, 32 + ("SINGLE", "DOUBLE").index(bond)]] = 1
    return values.to(device)


class Extractor:
    """只读取结构和位置。w 是整个回合共用的 [D] 或按药对独立的 [N,D]。"""

    def __init__(self, graphs, rows):
        self.bank = Fragments(graphs)
        self.device = graphs.device
        # 固定投影与策略采样相互独立，重评时不需要访问训练词表。
        rng = np.random.default_rng(42)

        def project(x):
            matrix = rng.standard_normal((x.size(1), DIM)) / np.sqrt(DIM)
            return x @ torch.as_tensor(matrix, device=self.device)

        x = project(self.bank.normalized)
        self.x, self.u, self.v = x.float(), project(x).float(), project(x).float()
        self.bonds = bond_features(self.bank.rules, self.device)
        self.size = len(rows)
        # 不给起点做全局补位，按 CSV 行号、两侧原始片段顺序展开。
        starts = [(i, a, b) for i, (left, right, _) in enumerate(rows)
                  for a, b in product(self.bank.by_size[left, 1], self.bank.by_size[right, 1])]
        self.owner, first, second = torch.tensor(starts, device=self.device).T
        self.starts = torch.stack((first, second), dim=1)
        self.start_features = self.pair_features(first, second)

    def pair_features(self, a, b):
        interaction = self.u[a] * self.v[b] + self.u[b] * self.v[a]
        return torch.cat([self.x[a] + self.x[b], interaction], dim=-1)

    def initial(self, weights):
        """逐行取最高分，平分时取最早出现的候选。"""
        if weights.ndim == 2:
            weights = weights[self.owner]
        scores = (self.start_features * weights).sum(-1)
        best = scores.new_full((self.size,), -torch.inf)
        best.scatter_reduce_(0, self.owner, scores, "amax")
        order = torch.arange(len(scores), device=self.device)
        winners = torch.where(scores == best[self.owner], order, len(scores))
        first = order.new_full((self.size,), len(scores))
        first.scatter_reduce_(0, self.owner, winners, "amin")
        return self.starts[first]

    def expansion(self, own, other, weights):
        """将 C 接回 X 后重新考虑与 Y 的配对，两个方向共享同一评分层。"""
        joined, added, rule = self.bank.moves[own].unbind(-1)
        own, other = own[:, None].expand_as(joined), other[:, None].expand_as(joined)
        features = torch.cat([self.x[own], self.x[added], self.x[other], self.bonds[rule],
                              self.pair_features(joined, other)], dim=-1)
        scores = (features * weights.unsqueeze(-2)).sum(-1)
        return scores.masked_fill(joined < 0, -torch.inf), joined

    @torch.no_grad()
    def select(self, weights):
        start, expand, stop = weights.split(HEADS, dim=-1)
        left, right = self.initial(start).unbind(-1)
        done = torch.zeros_like(left, dtype=torch.bool)
        for _ in range(MAX_EXPANSIONS):
            halt = (self.pair_features(left, right) * stop).sum(-1)
            a, next_a = self.expansion(left, right, expand)
            b, next_b = self.expansion(right, left, expand)
            # STOP 同分优先，之后先左后右。已停止的药对保持当前子图。
            choice = torch.cat([halt[:, None], a, b], dim=1).argmax(1)
            done = done | (choice == 0)
            take_left = choice <= a.size(1)
            column = ((choice - 1) % a.size(1))[:, None]
            left = torch.where(~done & take_left, next_a.gather(1, column).squeeze(1), left)
            right = torch.where(~done & ~take_left, next_b.gather(1, column).squeeze(1), right)
        return torch.stack((left, right), dim=1)


def subgraph_loader(policy, graphs, rows, settings, directory, split):
    """冻结策略后一次性提取，原始 CSV 的行号和原子位置随结果保存。"""
    extractor = Extractor(graphs, rows)
    bank = extractor.bank
    selection = extractor.select(policy["center"].to(graphs.device)).tolist()
    if policy["exploration"] == "random":
        # 按药对、按侧匹配片段数，从不同的连通子图中均匀抽取，避免重复扩展路径带来偏差。
        rng = random.Random(f"{policy['seed']}:{split}")
        for pair in selection:
            for side, index in enumerate(pair):
                part = bank.parts[index]
                pair[side] = rng.choice(bank.by_size[part.drug, len(part.fragments)])

    graph = lru_cache(maxsize=None)(bank.induced_graph)
    samples = []
    sizes = []
    with (directory / f"{split}_subgraphs.jsonl").open("w", encoding="utf-8") as stream:
        for i, ((left, right), row) in enumerate(zip(selection, rows, strict=True)):
            a, b = bank.parts[left], bank.parts[right]
            samples.append((graph(left), graph(right), row.label))
            sizes.append([len(a.fragments), len(b.fragments), len(a.atoms) + len(b.atoms)])
            stream.write(json.dumps(dict(row=i, left=a._asdict(), right=b._asdict())) + "\n")
    a, b, atoms = np.array(sizes).T
    stats = dict(pairs=len(rows), mean_expansions=float((a + b - 2).mean()),
                 mean_atoms=float(atoms.mean()), seed_only_rate=float((a + b == 2).mean()))
    (directory / f"{split}_subgraph_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return DataLoader(samples, batch_size=settings["batch_size"], shuffle=split == "train",
                      num_workers=settings["num_workers"], collate_fn=collate_pairs)
