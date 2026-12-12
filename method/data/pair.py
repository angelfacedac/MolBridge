"""按药对紧凑存放原子与化学键，供模型还原联合图输入。"""

from itertools import accumulate
from typing import NamedTuple, Sequence

import numpy as np
import torch
from torch import Tensor

from .cross_edges import cross_edge_indices
from .molecule import MoleculeEdges, MoleculeGraph


class SampledCrossEdges(NamedTuple):
    density: float
    seed: int
    indices: Tensor  # [3, E]，依次为药对、左原子、右原子。


class DrugPairBatch(NamedTuple):
    """原子按左 0、右 0、左 1、右 1 的顺序排列，化学键用这个连续编号。"""

    features: Tensor
    bond_index: Tensor
    bond_weight: Tensor
    pair_ptr: Tensor  # 药对在连续原子张量中的边界，长度为药对数加一。
    split: tuple[int, ...]  # 每个药对的右侧分子起点，使用连续原子编号。
    max_atoms: int  # 当前批次最长药对的原子数。

    cross_edges: SampledCrossEdges | None = None

    @classmethod
    def from_pairs(
        cls,
        pairs: Sequence[tuple[MoleculeEdges | MoleculeGraph, MoleculeEdges | MoleculeGraph]],
        *,
        cross_edge_density: float = 1.0,
        cross_edge_seed: int = 42,
    ) -> "DrugPairBatch":
        """将 [(左药, 右药), ...] 按原顺序打包。"""
        if not pairs:
            raise ValueError("药对批次不能为空")
        molecules = [graph.to_edges() if isinstance(graph, MoleculeGraph) else graph
                     for left, right in pairs for graph in (left, right)]
        starts = list(accumulate((len(graph.features) for graph in molecules), initial=0))
        pair_starts = starts[::2]
        features = torch.cat([graph.features for graph in molecules])
        bond_index = torch.cat([graph.bond_index for graph in molecules], dim=1)
        bond_weight = torch.cat([graph.bond_weight for graph in molecules])

        # 同一分子的所有键都加上该分子在大张量中的起点，整批只做一次。
        offsets = bond_index.new_tensor(starts[:-1])
        counts = bond_index.new_tensor([len(graph.bond_weight) for graph in molecules])
        bond_index = bond_index + offsets.repeat_interleave(counts, output_size=bond_index.size(1))
        max_atoms = max(end - start for start, end in zip(pair_starts, pair_starts[1:]))
        cross_edges = None
        if 0 < cross_edge_density < 1:
            coordinates = []
            for index, (left, right) in enumerate(zip(molecules[::2], molecules[1::2], strict=True)):
                atoms = cross_edge_indices(left, right, cross_edge_density, cross_edge_seed)
                pair_ids = np.full((1, atoms.shape[1]), index, dtype=atoms.dtype)
                coordinates.append(np.concatenate((pair_ids, atoms), axis=0))
            cross_edges = SampledCrossEdges(
                cross_edge_density, cross_edge_seed, bond_index.new_tensor(np.concatenate(coordinates, axis=1)),
            )
        return cls(features, bond_index, bond_weight, bond_index.new_tensor(pair_starts),
                   tuple(starts[1::2]), max_atoms, cross_edges)

    def to(self, device: torch.device) -> "DrugPairBatch":
        # 左右分界用于标记药物身份，恢复联合图只用药对边界。
        cross_edges = self.cross_edges
        if cross_edges is not None:
            cross_edges = cross_edges._replace(indices=cross_edges.indices.to(device))
        return DrugPairBatch(self.features.to(device), self.bond_index.to(device),
                             self.bond_weight.to(device), self.pair_ptr.to(device),
                             self.split, self.max_atoms, cross_edges)
