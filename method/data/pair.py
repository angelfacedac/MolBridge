"""按药对紧凑存放原子与化学键，供模型还原联合图输入。"""

from itertools import accumulate
from typing import Iterator, NamedTuple, Sequence

import torch
from torch import Tensor

from .molecule import MoleculeEdges, MoleculeGraph


class DrugPairBatch(NamedTuple):
    """原子按左 0、右 0、左 1、右 1 的顺序排列，化学键用这个连续编号。"""

    features: Tensor
    bond_index: Tensor
    bond_weight: Tensor
    pair_ptr: Tensor  # 药对在连续原子张量中的边界，长度为药对数加一。
    split: Tensor  # 每个药对的右侧分子起点，使用连续原子编号。
    max_atoms: int  # 当前批次最长药对的原子数。

    @classmethod
    def from_pairs(
        cls, pairs: Sequence[tuple[MoleculeEdges | MoleculeGraph, MoleculeEdges | MoleculeGraph]]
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
        return cls(features, bond_index, bond_weight, bond_index.new_tensor(pair_starts),
                   bond_index.new_tensor(starts[1::2]), max_atoms)

    def to(self, device: torch.device) -> "DrugPairBatch":
        return DrugPairBatch(self.features.to(device), self.bond_index.to(device),
                             self.bond_weight.to(device), self.pair_ptr.to(device),
                             self.split.to(device), self.max_atoms)

    def chunks(self, max_pair_nodes: int | None) -> Iterator["DrugPairBatch"]:
        """在 CPU 上按原子对数分块。保持药对顺序，超出预算的单个药对仍完整处理。"""
        if max_pair_nodes is None:
            yield self
            return
        if max_pair_nodes < 1:
            raise ValueError("max_pair_nodes 必须为正数")
        sizes = (self.split - self.pair_ptr[:-1]) * (self.pair_ptr[1:] - self.split)
        first = total = 0
        for index, size in enumerate(sizes.tolist()):
            if index > first and total + size > max_pair_nodes:
                yield self._slice(first, index)
                first, total = index, 0
            total += size
        yield self if first == 0 else self._slice(first, len(sizes))

    def _slice(self, first: int, end: int) -> "DrugPairBatch":
        """截取连续药对，将原子、化学键和左右分子的边界统一改成块内编号。"""
        ptr = self.pair_ptr[first:end + 1]
        start, stop = int(ptr[0]), int(ptr[-1])
        row = self.bond_index[0]
        keep = (start <= row) & (row < stop)
        return DrugPairBatch(
            self.features[start:stop], self.bond_index[:, keep] - start, self.bond_weight[keep],
            ptr - start, self.split[first:end] - start, int(ptr.diff().max()),
        )
