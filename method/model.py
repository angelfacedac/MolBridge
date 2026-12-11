"""MolBridge 的化学键、跨药注意力与多尺度图细化模型。"""

import math

import torch
from torch import Tensor, nn

from .data.molecule import ATOM_DIM
from .data.pair import DrugPairBatch


def assemble_pair(pairs: DrugPairBatch) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """从紧凑药对批次生成稠密特征、化学键图、补位掩码和真实原子索引。"""
    lengths = pairs.pair_ptr.diff()
    batch_size, width = len(lengths), pairs.max_atoms
    atom_count, atom_dim = pairs.features.shape
    device = pairs.features.device

    # 从连续原子编号算出所属药对及在该药对中的位置。
    pair_index = torch.arange(batch_size, device=device).repeat_interleave(lengths, output_size=atom_count)
    local_atom = torch.arange(atom_count, device=device) - pairs.pair_ptr[pair_index]
    flat_atom = pair_index * width + local_atom
    features = pairs.features.new_zeros((batch_size * width, atom_dim))
    features.index_copy_(0, flat_atom, pairs.features)

    row, column = pairs.bond_index
    bonds = pairs.bond_weight.new_zeros((batch_size, width, width))
    bonds[pair_index[row], local_atom[row], local_atom[column]] = pairs.bond_weight
    padding = torch.arange(width, device=device)[None, :] >= lengths[:, None]
    return features.view(batch_size, width, atom_dim), bonds, padding, flat_atom


def cross_drug_mask(batch: DrugPairBatch, padding_mask: Tensor) -> Tensor:
    """标记属于同一药对、不同药物的真实原子对。"""
    left_lengths = batch.pair_ptr.new_tensor(batch.split) - batch.pair_ptr[:-1]
    positions = torch.arange(padding_mask.size(1), device=padding_mask.device)
    left = positions < left_lengths[:, None]
    real = ~padding_mask
    return (left[:, :, None] != left[:, None, :]) & real[:, :, None] & real[:, None, :]


class GraphRefinementBlock(nn.Module):
    """将自身表示和两路消息拼接，再更新原子。"""

    def __init__(self, hidden_dim: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(3 * hidden_dim, ffn_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self, atoms: Tensor, bond_messages: Tensor, cross_messages: Tensor,
        real_indices: Tensor | None = None,
    ) -> Tensor:
        batch_size, width, hidden_dim = atoms.shape
        if real_indices is not None:
            # 先取出真实原子，再拼接，省去补位行的 FFN 计算。
            atoms = atoms.flatten(0, 1).index_select(0, real_indices)
            bond_messages = bond_messages.flatten(0, 1).index_select(0, real_indices)
            cross_messages = cross_messages.flatten(0, 1).index_select(0, real_indices)
        inputs = torch.cat((atoms, bond_messages, cross_messages), dim=-1)
        updated = self.norm(atoms + self.ffn(inputs))
        if real_indices is None:
            return updated
        restored = updated.new_zeros((batch_size * width, hidden_dim))
        restored.index_copy_(0, real_indices, updated)
        return restored.view(batch_size, width, hidden_dim)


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
    ):
        super().__init__()
        if num_classes < 1 or num_layers < 1:
            raise ValueError("类别数和图细化层数必须大于零")
        if hidden_dim < 1:
            raise ValueError("隐藏维度必须大于零")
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
        self.cross_qk = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.attention_scale = math.sqrt(hidden_dim)

    def cross_messages(self, atoms: Tensor, cross_mask: Tensor, no_cross_neighbors: Tensor) -> Tensor:
        """单头 Q/K 在对侧原子上打分，再聚合对侧的当前表示。"""
        query, key = self.cross_qk(atoms).chunk(2, dim=-1)
        scores = (query / self.attention_scale) @ key.transpose(-2, -1)
        scores.masked_fill_(~cross_mask, float("-inf"))
        # 没有候选邻居的接收行先用有限分数计算，避免 Softmax 产生 NaN。
        scores.masked_fill_(no_cross_neighbors, 0)
        weights = scores.softmax(dim=-1)
        return (weights @ atoms).masked_fill(no_cross_neighbors, 0)

    def forward(self, batch: DrugPairBatch) -> Tensor:
        """编码药对原子，逐轮拼接两路消息，最后读出药对分数。"""
        atom_features, bonds, padding_mask, flat_atom = assemble_pair(batch)
        # 原子自身单独进入 FFN 和残差，化学键消息只来自相邻原子。
        bonds.diagonal(dim1=-2, dim2=-1).zero_()
        atoms = self.atom_encoder(atom_features)
        cross_mask = cross_drug_mask(batch, padding_mask)
        no_cross_neighbors = ~cross_mask.any(dim=-1, keepdim=True)
        real_indices = flat_atom if len(flat_atom) < padding_mask.numel() else None

        # 读出同时使用初始特征与每一层的输出，保留不同传播深度的信息。
        multiscale = atoms
        for block in self.blocks:
            bond_messages = bonds @ atoms
            cross_messages = self.cross_messages(atoms, cross_mask, no_cross_neighbors)
            atoms = block(atoms, bond_messages, cross_messages, real_indices)
            multiscale = multiscale + atoms
        pair_features = multiscale.masked_fill(padding_mask.unsqueeze(-1), 0).sum(dim=1)
        return self.classifier(pair_features)
