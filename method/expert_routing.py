"""分开聚合化学键消息和跨药消息，再按中心原子与传播轮次融合。"""

import torch
from torch import Tensor, nn

from .data.pair import DrugPairBatch


def drug_atom_masks(batch: DrugPairBatch, padding_mask: Tensor) -> Tensor:
    """按药对内的左右分界标记真实原子，返回 [药对数, 左右两侧, 原子数]。"""
    left_lengths = batch.pair_ptr.new_tensor(batch.split) - batch.pair_ptr[:-1]
    positions = torch.arange(padding_mask.size(1), device=padding_mask.device)
    left = positions < left_lengths[:, None]
    real = ~padding_mask
    return torch.stack((left & real, ~left & real), dim=1)


class ExpertRouting(nn.Module):
    """两个非线性专家和一个路由器，供所有图细化层共享。"""

    def __init__(self, hidden_dim: int, num_layers: int):
        super().__init__()
        self.bond_expert = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.cross_expert = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.router = nn.Linear(hidden_dim + num_layers, 2)
        self.register_buffer("round_codes", torch.eye(num_layers), persistent=False)

    def routing_weights(self, atoms: Tensor, step: int) -> Tensor:
        round_code = self.round_codes[step].to(dtype=atoms.dtype)
        round_code = round_code.expand(*atoms.shape[:-1], -1)
        return self.router(torch.cat((atoms, round_code), dim=-1)).softmax(dim=-1)

    def forward(self, atoms: Tensor, bonds: Tensor, drug_masks: Tensor, step: int) -> Tensor:
        bond_messages = bonds @ self.bond_expert(atoms)

        # 非线性专家先逐原子计算，再对两侧分别取均值并发给对侧。
        members = drug_masks.to(dtype=atoms.dtype)
        mean_weights = members / members.sum(dim=-1, keepdim=True).clamp_min(1)
        side_means = mean_weights @ self.cross_expert(atoms)
        left = drug_masks[:, 0].unsqueeze(-1)
        cross_messages = torch.where(left, side_means[:, 1:2], side_means[:, :1])

        bond_weight, cross_weight = self.routing_weights(atoms, step).split(1, dim=-1)
        messages = bond_weight * bond_messages + cross_weight * cross_messages
        return messages.masked_fill(~drug_masks.any(dim=1).unsqueeze(-1), 0)
