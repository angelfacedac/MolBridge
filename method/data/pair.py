"""按药对紧凑存放原子与化学键，供模型还原联合图输入。"""

from itertools import accumulate
from typing import NamedTuple, Sequence

import torch
from torch import Tensor

from .molecule import MoleculeEdges, MoleculeGraph


class DrugPairBatch(NamedTuple):
    """原子按左 0、右 0、左 1、右 1 的顺序排列，化学键用这个连续编号。"""

    features: Tensor
    bond_index: Tensor
    bond_weight: Tensor
    pair_ptr: Tensor  # 药对在连续原子张量中的边界，长度为药对数加一。
    split: tuple[int, ...]  # 每个药对的右侧分子起点，使用连续原子编号。
    max_atoms: int  # 当前批次最长药对的原子数。

    @classmethod
    def from_columns(
        cls, first: Sequence[MoleculeEdges | MoleculeGraph], second: Sequence[MoleculeEdges | MoleculeGraph]
    ) -> "DrugPairBatch":
        if len(first) != len(second) or not first:
            raise ValueError("药对两侧的分子数量必须相同且非空")
        molecules = [graph.to_edges() if isinstance(graph, MoleculeGraph) else graph
                     for pair in zip(first, second) for graph in pair]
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
        return cls(features, bond_index, bond_weight, bond_index.new_tensor(pair_starts),
                   tuple(starts[1::2]), max_atoms)

    def to(self, device: torch.device) -> "DrugPairBatch":
        # 左右分界用于标记药物身份，恢复联合图只用药对边界。
        return DrugPairBatch(self.features.to(device), self.bond_index.to(device),
                             self.bond_weight.to(device), self.pair_ptr.to(device),
                             self.split, self.max_atoms)
