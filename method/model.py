"""MolBridge 的分子内多尺度编码与跨药交叉注意力。"""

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
    """沿一侧药物的化学键传播，用 OPT-000/3 的两次残差更新原子。"""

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

    def forward(self, atoms: Tensor, adjacency: Tensor, real_indices: Tensor | None = None) -> Tensor:
        messages = adjacency @ atoms
        atoms = self.message_norm(atoms + messages)
        if real_indices is None:
            return self.ffn_norm(atoms + self.ffn(atoms))

        # LayerNorm 和 FFN 都逐原子计算，补位行可跳过，传播前再恢复批次形状。
        flat_atoms = atoms.flatten(0, 1)
        real_atoms = flat_atoms.index_select(0, real_indices)
        updated = self.ffn_norm(real_atoms + self.ffn(real_atoms))
        return updated.new_zeros(flat_atoms.shape).index_copy_(0, real_indices, updated).view_as(atoms)


class MolBridge(nn.Module):
    """保留两个分子的各轮原子表示，通过双向交叉注意力预测 DDI。"""

    def __init__(
        self,
        num_classes: int,
        atom_dim: int = ATOM_DIM,
        hidden_dim: int = 256,
        ffn_dim: int = 2048,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
        classifier_dim: int = 256,
        cross_attention_scales: str = "all",
        cross_attention_readout: str = "sum",
    ):
        super().__init__()
        if num_classes < 1 or num_layers < 1:
            raise ValueError("类别数和图细化层数必须大于零")
        if hidden_dim < 1 or num_heads < 1 or hidden_dim % num_heads != 0:
            raise ValueError("隐藏维度和头数须为正整数，且隐藏维度须能被头数整除")
        if cross_attention_scales not in ("all", "same", "grouped"):
            raise ValueError("cross_attention_scales 必须为 all、same 或 grouped")
        if cross_attention_readout not in ("sum", "product", "residual", "residual_norm_z"):
            raise ValueError("cross_attention_readout 必须为 sum、product、residual 或 residual_norm_z")
        self.cross_attention_scales = cross_attention_scales
        self.cross_attention_readout = cross_attention_readout

        self.atom_encoder = nn.Sequential(
            nn.Linear(atom_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList(
            GraphRefinementBlock(hidden_dim, ffn_dim, dropout) for _ in range(num_layers)
        )
        # 两个交互方向共用投影与输出映射。
        self.cross_attention = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        if cross_attention_readout == "residual_norm_z":
            self.attention_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(2 * hidden_dim, classifier_dim),
            nn.ReLU(),
            nn.LayerNorm(classifier_dim),
            nn.Dropout(dropout),
            nn.Linear(classifier_dim, num_classes),
        )

    def encode_scales(self, drug: PaddedDrug) -> Tensor:
        """沿本分子的化学键传播，保留 [批次, 尺度, 原子, 特征]。"""
        atoms = self.atom_encoder(drug.features)
        states = [atoms]
        for block in self.blocks:
            atoms = block(atoms, drug.bonds, drug.real_indices)
            states.append(atoms)
        return torch.stack(states, dim=1)

    def _attend(self, query: Tensor, source: Tensor, source_padding: Tensor) -> Tensor:
        """每个查询只在给定的对侧序列内做 Softmax，忽略补位原子。"""
        output, _ = self.cross_attention(
            query=query, key=source, value=source, key_padding_mask=source_padding, need_weights=False,
        )
        return output

    def cross_readout(
        self, query: Tensor, source: Tensor, query_padding: Tensor, source_padding: Tensor,
    ) -> Tensor:
        """从对侧读取信息，按真实原子和尺度求和。"""
        batch_size, scales, _, hidden_dim = query.shape
        if self.cross_attention_scales == "grouped":
            # 查询之间互不影响，一次可算本侧的全部尺度。对侧逐尺度归一化，再等权融合。
            queries = query.flatten(1, 2)
            attended = sum(
                self._attend(queries, atoms, source_padding) for atoms in source.unbind(dim=1)
            ) / source.size(1)
        elif self.cross_attention_scales == "same":
            # 每个尺度作为独立样本，只与对侧同尺度配对。
            attended = self._attend(
                query.flatten(0, 1), source.flatten(0, 1), source_padding.repeat_interleave(scales, dim=0),
            )
        else:
            # all 让对侧所有尺度的原子共同参与一次 Softmax。
            attended = self._attend(
                query.flatten(1, 2), source.flatten(1, 2), source_padding.repeat(1, scales),
            )

        attended = attended.reshape_as(query)
        # query 是本侧原子在当前尺度的原始表示，attended 是它从对侧读到的向量。
        if self.cross_attention_readout == "product":
            attended = query * attended
        elif self.cross_attention_readout == "residual":
            attended = query + attended
        elif self.cross_attention_readout == "residual_norm_z":
            # 仅归一化输出投影后的 z，四个尺度和两个方向共享参数。
            attended = query + self.attention_norm(attended)
        attended = attended.masked_fill(query_padding[:, None, :, None], 0)
        return attended.reshape(batch_size, -1, hidden_dim).sum(dim=1)

    def forward(self, batch: DrugPairBatch) -> Tensor:
        left, right = assemble_drugs(batch)
        left_scales = self.encode_scales(left)
        right_scales = self.encode_scales(right)
        left_readout = self.cross_readout(left_scales, right_scales, left.padding_mask, right.padding_mask)
        right_readout = self.cross_readout(right_scales, left_scales, right.padding_mask, left.padding_mask)
        return self.classifier(torch.cat((left_readout, right_readout), dim=-1))
