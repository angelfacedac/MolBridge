"""OPT-004/17 从 BRICS 片段出发，枚举两步内可到达的单侧连通子图。"""

from collections import defaultdict, deque
from typing import NamedTuple

import networkx as nx
import torch
from torch.nn import functional as F

from ..data.molecule import MoleculeEdges


MAX_EXPANSIONS = 2


class Part(NamedTuple):
    drug: str
    fragments: tuple[int, ...]
    atoms: tuple[int, ...]


def fragment_graph(graph):
    """片段按原图中最小原子编号排序。未参与任何键的单原子也有独立编号。"""
    edges = [tuple(edge) for edge in graph.bridges.tolist()]
    cuts = set(edges)
    g = nx.Graph()
    g.add_nodes_from(range(len(graph.features)))
    g.add_edges_from((i, j) for i, j in graph.bond_index.T.tolist() if i < j and (i, j) not in cuts)
    fragments = [sorted(group) for group in nx.connected_components(g)]
    owner = {atom: i for i, atoms in enumerate(fragments) for atom in atoms}
    return fragments, [(owner[a], owner[b]) for a, b in edges]


class Fragments:
    """每个位置保留独立的编号。不同扩展顺序到达同一子图时共用该子图的 WL 特征。"""

    def __init__(self, graphs):
        self.graphs = graphs
        self.parts = []
        self.by_size = defaultdict(list)
        keys, moves = [], []
        # 每个动作记录接回后的子图、新增片段和连接键。空动作由 -1 补位。
        rules = sorted({r for rows in graphs.edge_rules.values() for r in rows})
        rule_ids = {key: i for i, key in enumerate(rules)}
        self.rules = rules
        for drug, graph in graphs.graphs.items():
            fragments, edges = fragment_graph(graph)
            if len(edges) > 63:
                raise ValueError("每种药最多支持 63 个 BRICS 候选键")
            base = len(self.parts)
            frontier = deque((i,) for i in range(len(fragments)))
            # 先登记全部单片段，再登记相邻的两片段和三片段。
            ids = {group: base + i for i, group in enumerate(frontier)}
            while frontier:
                group = frontier.popleft()
                index = len(self.parts)
                atoms = sorted(i for f in group for i in fragments[f])
                self.parts.append(Part(drug, group, tuple(atoms)))
                self.by_size[drug, len(group)].append(index)
                removed = (1 << len(edges)) - 1
                next_moves = []
                for k, (a, b) in enumerate(edges):
                    if a in group and b in group:
                        removed &= ~(1 << k)
                    elif (a in group or b in group) and len(group) <= MAX_EXPANSIONS:
                        new = b if a in group else a
                        union = tuple(sorted((*group, new)))
                        if union not in ids:
                            ids[union] = base + len(ids)
                            frontier.append(union)
                        rule = graphs.edge_rules[drug][k]
                        next_moves.append((ids[union], base + new, rule_ids[rule]))
                keys.append((graphs.ids[drug], removed))
                moves.append(next_moves)

        width = max(1, max(map(len, moves)))
        self.moves = torch.tensor([row + [(-1, 0, 0)] * (width - len(row)) for row in moves],
                                  device=graphs.device)
        # 切去所有未选中的 BRICS 键，聚合时也排除所有未选原子。
        keep = torch.zeros(len(keys), graphs.offsets.size(1), dtype=torch.bool)
        for i, part in enumerate(self.parts):
            keep[i, list(part.atoms)] = True
        keys = torch.tensor(keys, device=graphs.device)
        self.normalized = torch.cat([
            F.normalize(graphs.counts(*batch.T, keep=mask.to(graphs.device)).double())
            for batch, mask in zip(keys.split(1024), keep.split(1024))
        ])

    def induced_graph(self, index):
        """重排选中原子的局部编号，保留内部双向键、自环和原始特征。"""
        part = self.parts[index]
        graph = self.graphs.graphs[part.drug]
        atoms = torch.tensor(part.atoms)
        local = torch.full((len(graph.features),), -1, dtype=torch.long)
        local[atoms] = torch.arange(len(atoms))
        edges = local[graph.bond_index]
        inside = (edges >= 0).all(0)
        return MoleculeEdges.from_tensors(graph.features[atoms], edges[:, inside], graph.bond_weight[inside])
