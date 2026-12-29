"""固定原子特征和 BRICS 候选位置，按三跳以内的局部切法查 WL 计数。"""

from functools import lru_cache
from hashlib import blake2b

import numpy as np
import torch

from ..data.brics import brics_rules
from ..data.molecule import canonical_molecule


BINS = 2048


def _color(data):
    return blake2b(data, digest_size=8).digest()


def _local_tables(graph):
    """一行对应一个原子。其 WL 编号只取决于三跳内能经过的候选键。"""
    base = [_color(b"a" + row.tobytes()) for row in graph.features.numpy().astype("<f4")]
    bits = {tuple(edge): 1 << k for k, edge in enumerate(graph.bridges.tolist())}
    neighbors = [[] for _ in base]
    for i, j in graph.bond_index.T.tolist():
        if i != j:
            neighbors[i].append((j, bits.get((min(i, j), max(i, j)), 0)))

    @lru_cache(maxsize=None)
    def relevant(i, level):
        if not level:
            return 0
        mask = 0
        for j, bit in neighbors[i]:
            mask |= bit | relevant(j, level - 1)
        return mask

    @lru_cache(maxsize=None)
    def color(i, level, removed):
        if not level:
            return base[i]
        center = color(i, level - 1, removed & relevant(i, level - 1))
        adjacent = sorted(color(j, level - 1, removed & relevant(j, level - 1))
                          for j, bit in neighbors[i] if not removed & bit)
        return _color(bytes([level]) + center + b"".join(adjacent))

    for i in range(len(base)):
        local = [bit for bit in bits.values() if bit & relevant(i, 3)]
        masks = [0]
        for bit in local:
            masks += [mask | bit for mask in masks]
        yield local, [[int.from_bytes(color(i, t, mask & relevant(i, t))[:2], "little") % BINS
                       for t in range(4)] for mask in masks]
    color.cache_clear()
    relevant.cache_clear()


class WLGraphs:
    """紧凑查表。每个分子用一个整数的各位记录已切的 BRICS 键。"""

    def __init__(self, cache, device):
        self.device = device
        self.ids = {s: i for i, s in enumerate(cache)}
        self.graphs = {}
        self.edge_rules = {}
        # 补位原子查第 0 行，计入额外的桶，返回时丢掉该桶。
        colors = [[BINS] * 4]
        width = max(len(g.features) for g in cache.values())
        offsets = np.zeros((len(cache), width), dtype=np.int64)
        local_bits = []
        for smiles, original in cache.items():
            rules = brics_rules(canonical_molecule(smiles))
            edges = list(rules)
            self.edge_rules[smiles] = tuple(rules.values())
            graph = original._replace(bridges=torch.tensor(edges, dtype=torch.long).reshape(-1, 2))
            self.graphs[smiles] = graph
            for atom, (bits, table) in enumerate(_local_tables(graph)):
                index = self.ids[smiles], atom
                offsets[index] = len(colors)
                colors.extend(table)
                for k, bit in enumerate(bits):
                    if k == len(local_bits):
                        local_bits.append(np.zeros_like(offsets))
                    local_bits[k][index] = bit
        self.sizes = np.array([len(g.bridges) for g in self.graphs.values()])
        self.offsets = torch.as_tensor(offsets, device=device)
        bits = np.stack(local_bits, axis=-1) if local_bits else np.zeros((*offsets.shape, 0), dtype=np.int64)
        self.bits = torch.as_tensor(bits, device=device)
        self.place = 1 << torch.arange(len(local_bits), device=device)
        self.colors = torch.tensor(colors, device=device)

    def counts(self, drug, removed, *, keep=None):
        """同一批中每行各自选一个分子和切法，返回未归一化的 [行数,2048]。"""
        # 将分子掩码压缩为每个原子的局部查表下标。
        active = (self.bits[drug] & removed[:, None, None]) != 0
        rows = self.offsets[drug] + (active * self.place).sum(-1)
        colors = self.colors[rows]
        if keep is not None:
            # /17 已切断子图边界，未选中的原子和补位原子一样不参与计数。
            colors = colors.masked_fill(~keep.unsqueeze(-1), BINS)
        buckets = colors.flatten(1)
        hist = torch.zeros(len(rows), BINS + 1, device=self.device)
        hist.scatter_add_(1, buckets, torch.ones_like(buckets, dtype=hist.dtype))
        return hist[:, :BINS]
