"""MolBridge 的单向、双向跨药传播和多尺度读出。"""

import math
from fractions import Fraction
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .data.molecule import ATOM_DIM
from .data.pair import DrugPairBatch


class PaddedDrug(NamedTuple):
    """一侧药物的批量特征、化学键和真实原子位置。"""

    features: Tensor
    bonds: Tensor
    padding_mask: Tensor
    real_indices: Tensor | None


class TopKRound(NamedTuple):
    """实际传播使用的跨药边及两侧各接收原子的保留权重和。"""

    edges: Tensor
    left_mass: Tensor
    right_mass: Tensor


def assemble_drugs(pairs: DrugPairBatch) -> tuple[PaddedDrug, PaddedDrug]:
    """从紧凑药对批次分别组装两侧药物，同侧按最长分子补位。"""
    starts = pairs.pair_ptr[:-1]
    splits = pairs.pair_ptr.new_tensor(pairs.split)
    ends = pairs.pair_ptr[1:]
    lengths = (splits - starts, ends - splits)
    widths = torch.stack((lengths[0].max(), lengths[1].max())).tolist()
    batch_size = len(starts)
    atom_dim = pairs.features.size(-1)
    device = pairs.features.device

    atom_ids = torch.arange(len(pairs.features), device=device)
    pair_ids = torch.arange(batch_size, device=device).repeat_interleave(
        ends - starts, output_size=len(pairs.features),
    )
    right = atom_ids >= splits[pair_ids]
    local_atoms = atom_ids - torch.where(right, splits[pair_ids], starts[pair_ids])

    row, column = pairs.bond_index
    drugs = []
    for side, counts, width in zip((~right, right), lengths, widths, strict=True):
        indices = side.nonzero(as_tuple=True)[0]
        flat_atoms = pair_ids[indices] * width + local_atoms[indices]
        features = pairs.features.new_zeros((batch_size * width, atom_dim))
        features.index_copy_(0, flat_atoms, pairs.features[indices])

        # 缓存中的化学键坐标始终落在同一个分子内。
        bonds = pairs.bond_weight.new_zeros((batch_size, width, width))
        edge_ids = side[row].nonzero(as_tuple=True)[0]
        edge_row, edge_column = row[edge_ids], column[edge_ids]
        bonds[pair_ids[edge_row], local_atoms[edge_row], local_atoms[edge_column]] = pairs.bond_weight[edge_ids]
        padding = torch.arange(width, device=device)[None, :] >= counts[:, None]
        real_indices = flat_atoms if flat_atoms.numel() < batch_size * width else None
        drugs.append(PaddedDrug(features.view(batch_size, width, atom_dim), bonds, padding, real_indices))
    return drugs[0], drugs[1]


class GraphRefinementBlock(nn.Module):
    """按 OPT-000/3 的两次残差更新接收侧原子。"""

    def __init__(self, hidden_dim: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.message_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
            nn.Dropout(dropout),
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)

    def forward(self, atoms: Tensor, messages: Tensor, real_indices: Tensor | None) -> Tensor:
        atoms = self.message_norm(atoms + messages)
        if real_indices is None:
            return self.ffn_norm(atoms + self.ffn(atoms))

        # FFN 只处理真实原子，更新后恢复稠密批次以供下一轮传播。
        flat_atoms = atoms.flatten(0, 1)
        real_atoms = flat_atoms.index_select(0, real_indices)
        updated = self.ffn_norm(real_atoms + self.ffn(real_atoms))
        return updated.new_zeros(flat_atoms.shape).index_copy_(0, real_indices, updated).view_as(atoms)


class MolBridge(nn.Module):
    """预测每个药对的事件分数，输出形状为 [药对数, 类别数]。"""

    def __init__(
        self,
        num_classes: int,
        atom_dim: int = ATOM_DIM,
        hidden_dim: int = 256,
        ffn_dim: int = 2048,
        num_layers: int = 3,
        dropout: float = 0.1,
        classifier_dim: int = 256,
        cross_propagation: str = "independent",
        cross_edge_density: float = 1.0,
        cross_edge_seed: int = 42,
        cross_edge_selection: str = "random",
    ):
        super().__init__()
        if num_classes < 1 or num_layers < 1 or hidden_dim < 1:
            raise ValueError("类别数、图细化层数和隐藏维度必须大于零")
        if cross_propagation not in ("independent", "joint"):
            raise ValueError("cross_propagation 必须为 independent 或 joint")
        if not 0 <= cross_edge_density <= 1:
            raise ValueError("cross_edge_density 必须在 [0, 1] 内")
        if cross_edge_selection not in ("random", "topk"):
            raise ValueError("cross_edge_selection 必须为 random 或 topk")
        if cross_propagation == "independent" and (cross_edge_density != 1 or cross_edge_selection == "topk"):
            raise ValueError("跨药边密度消融需要 cross_propagation: joint")
        if type(cross_edge_seed) is not int or cross_edge_seed < 0:
            raise ValueError("cross_edge_seed 必须是非负整数")
        self.cross_propagation = cross_propagation
        self.cross_edge_density = cross_edge_density
        self.cross_edge_seed = cross_edge_seed
        self.topk_density = (
            Fraction(str(cross_edge_density)) if cross_edge_selection == "topk" and 0 < cross_edge_density < 1 else None
        )
        self.atom_encoder = nn.Sequential(
            nn.Linear(atom_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList(
            GraphRefinementBlock(hidden_dim, ffn_dim, dropout) for _ in range(num_layers)
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, classifier_dim),
            nn.ReLU(),
            nn.LayerNorm(classifier_dim),
            nn.Dropout(dropout),
            nn.Linear(classifier_dim, num_classes),
        )
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.attention_scale = math.sqrt(hidden_dim)

    def _cross_scores(self, receivers: Tensor, senders: Tensor) -> Tensor:
        query = self.query(receivers)
        key = self.key(senders)
        return (query / self.attention_scale) @ key.transpose(-2, -1)

    def cross_messages(
        self, receivers: Tensor, senders: Tensor, sender_padding: Tensor, edge_mask: Tensor | None = None,
    ) -> Tensor:
        """对每个接收原子，只在允许发送消息的真实原子间归一化。"""
        scores = self._cross_scores(receivers, senders)
        blocked = sender_padding[:, None, :]
        if edge_mask is not None:
            blocked = blocked | ~edge_mask
        no_senders = blocked.all(dim=-1, keepdim=True)
        scores.masked_fill_(blocked, float("-inf"))
        # 允许整行没有发送原子，避免全 -inf 的 Softmax。
        scores.masked_fill_(no_senders, 0)
        return (scores.softmax(dim=-1) @ senders).masked_fill(no_senders, 0)

    def _messages(
        self, drug: PaddedDrug, atoms: Tensor, senders: Tensor, source: PaddedDrug, edge_mask: Tensor | None = None,
    ) -> Tensor:
        messages = drug.bonds @ atoms
        if self.cross_edge_density == 0:
            return messages
        return messages + self.cross_messages(atoms, senders, source.padding_mask, edge_mask)

    def _topk_messages(
        self, left_atoms: Tensor, right_atoms: Tensor, left_padding: Tensor, right_padding: Tensor,
        valid_edges: Tensor, edge_counts: Tensor, trace: list[TopKRound] | None,
    ) -> tuple[Tensor, Tensor]:
        """在全部真实发送原子上归一化，再用对称排序选出双向边。"""
        left_weights = self._cross_scores(left_atoms, right_atoms).masked_fill(
            right_padding[:, None, :], float("-inf"),
        ).softmax(dim=-1)
        right_weights = self._cross_scores(right_atoms, left_atoms).masked_fill(
            left_padding[:, None, :], float("-inf"),
        ).softmax(dim=-1)

        # 边索引由硬排序决定。保留的权重继续参与反传，同分按原子索引排序。
        with torch.no_grad():
            scores = (left_weights + right_weights.transpose(-2, -1)) * 0.5
            scores.masked_fill_(~valid_edges, float("-inf"))
            ranked = scores.flatten(1).argsort(dim=1, descending=True, stable=True)
            keep = torch.arange(ranked.size(1), device=ranked.device)[None, :] < edge_counts[:, None]
            edges = torch.zeros_like(keep).scatter_(1, ranked, keep).view_as(scores)
        left_weights = left_weights.masked_fill(~edges, 0)
        right_weights = right_weights.masked_fill(~edges.transpose(-2, -1), 0)
        if trace is not None:
            trace.append(TopKRound(edges, left_weights.sum(dim=-1), right_weights.sum(dim=-1)))
        return left_weights @ right_atoms, right_weights @ left_atoms

    def _bond_states(self, drug: PaddedDrug, atoms: Tensor) -> list[Tensor]:
        """每轮开始时的纯化学键状态，复用同轮的图细化层。"""
        states = [atoms]
        for step in range(len(self.blocks) - 1):
            atoms = self.blocks[step](atoms, drug.bonds @ atoms, drug.real_indices)
            states.append(atoms)
        return states

    def _directed_readout(
        self, receiver: PaddedDrug, atoms: Tensor, source: PaddedDrug, source_states: list[Tensor],
    ) -> Tensor:
        """完整更新一侧，跨药消息仅从对侧纯化学键轨迹读取。"""
        multiscale = atoms
        for block, senders in zip(self.blocks, source_states, strict=True):
            messages = self._messages(receiver, atoms, senders, source)
            atoms = block(atoms, messages, receiver.real_indices)
            multiscale = multiscale + atoms
        return multiscale

    def _joint_readout(
        self, left: PaddedDrug, left_atoms: Tensor, right: PaddedDrug, right_atoms: Tensor,
        left_edges: Tensor | None = None, trace: list[TopKRound] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """每轮先计算两个方向的消息，再同步更新两侧。"""
        right_edges = None if left_edges is None else left_edges.transpose(-2, -1)
        if self.topk_density is not None:
            valid_edges = ~left.padding_mask[:, :, None] & ~right.padding_mask[:, None, :]
            # 用整数计算 ceil，避免浮点乘法误多选一条边。
            count = (~left.padding_mask).sum(dim=1) * (~right.padding_mask).sum(dim=1)
            numerator, denominator = self.topk_density.as_integer_ratio()
            largest_pair = left_atoms.size(1) * right_atoms.size(1)
            if largest_pair * numerator + denominator - 1 <= torch.iinfo(torch.long).max:
                edge_counts = (count * numerator + denominator - 1) // denominator
            else:
                edge_counts = count.new_tensor([math.ceil(self.topk_density * size) for size in count.tolist()])

        left_multiscale, right_multiscale = left_atoms, right_atoms
        for block in self.blocks:
            if self.topk_density is None:
                left_messages = self._messages(left, left_atoms, right_atoms, right, left_edges)
                right_messages = self._messages(right, right_atoms, left_atoms, left, right_edges)
            else:
                left_cross, right_cross = self._topk_messages(
                    left_atoms, right_atoms, left.padding_mask, right.padding_mask, valid_edges, edge_counts, trace,
                )
                left_messages = left.bonds @ left_atoms + left_cross
                right_messages = right.bonds @ right_atoms + right_cross
            left_atoms = block(left_atoms, left_messages, left.real_indices)
            right_atoms = block(right_atoms, right_messages, right.real_indices)
            left_multiscale = left_multiscale + left_atoms
            right_multiscale = right_multiscale + right_atoms
        return left_multiscale, right_multiscale

    def forward(self, batch: DrugPairBatch, *, trace: list[TopKRound] | None = None) -> Tensor:
        if trace is not None and self.topk_density is None:
            raise ValueError("逐轮结构统计需要 0 < cross_edge_density < 1 的 topk 模式")
        left, right = assemble_drugs(batch)
        left_atoms = self.atom_encoder(left.features)
        right_atoms = self.atom_encoder(right.features)

        if self.cross_propagation == "independent":
            left_states = self._bond_states(left, left_atoms)
            right_states = self._bond_states(right, right_atoms)
            left_features = self._directed_readout(left, left_atoms, right, right_states)
            right_features = self._directed_readout(right, right_atoms, left, left_states)
        else:
            left_edges = None
            if self.topk_density is None and 0 < self.cross_edge_density < 1:
                selection = batch.cross_edges
                if (selection is None or selection.density != self.cross_edge_density
                        or selection.seed != self.cross_edge_seed):
                    raise ValueError("稀疏传播需要按相同密度和种子组批")
                # 每对坐标只存一次，另一方向复用转置后的掩码。
                left_edges = torch.zeros(
                    (len(left_atoms), left_atoms.size(1), right_atoms.size(1)),
                    dtype=torch.bool, device=left_atoms.device,
                )
                left_edges[tuple(selection.indices)] = True
            left_features, right_features = self._joint_readout(
                left, left_atoms, right, right_atoms, left_edges, trace,
            )

        left_readout = left_features.masked_fill(left.padding_mask.unsqueeze(-1), 0).sum(dim=1)
        right_readout = right_features.masked_fill(right.padding_mask.unsqueeze(-1), 0).sum(dim=1)
        return self.classifier(left_readout + right_readout)
