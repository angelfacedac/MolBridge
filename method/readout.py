"""INV-004/OPT-002/1 在药对内为全部跨分子子结构配对分配权重。"""

import math

import torch
from torch import Tensor, nn

from .data.pair import DrugPairBatch


def _side(atoms: Tensor, start: Tensor, length: Tensor, width: int) -> tuple[Tensor, Tensor]:
    """按每个分子的起点和长度取出一侧，将原子和尺度展平成同一维。"""
    positions = torch.arange(width, device=atoms.device)
    valid = positions < length[:, None]
    # 补位借用下标 0 避免越界，打分时由 valid 排除。
    indices = (start[:, None] + positions).masked_fill(~valid, 0)
    rows = torch.arange(len(atoms), device=atoms.device)[:, None]
    features = atoms[rows, indices].flatten(1, 2)
    return features, valid.repeat_interleave(atoms.size(2), dim=1)


class GlobalSoftmaxReadout(nn.Module):
    """用同一张配对权重矩阵决定左右两侧各自保留哪些子结构。"""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def weights(
        self, left: Tensor, right: Tensor, left_valid: Tensor, right_valid: Tensor
    ) -> tuple[Tensor, Tensor]:
        """同一药对的所有有效组合共同归一化，沿两个方向分别求和。"""
        query = self.query(left) / math.sqrt(self.query.out_features)
        scores = query @ self.key(right).transpose(1, 2)
        scores.masked_fill_(~left_valid[:, :, None], -torch.inf)
        scores.masked_fill_(~right_valid[:, None, :], -torch.inf)
        joint = scores.flatten(1).softmax(dim=1).view_as(scores)
        return joint.sum(dim=2), joint.sum(dim=1)

    def forward(self, states: list[Tensor], batch: DrugPairBatch) -> Tensor:
        atoms = torch.stack(states, dim=2)  # [药对, 原子, 尺度, 隐藏维度]
        n = batch.split - batch.pair_ptr[:-1]
        m = batch.pair_ptr[1:] - batch.split
        left, left_valid = _side(atoms, torch.zeros_like(n), n, batch.max_side_atoms[0])
        right, right_valid = _side(atoms, n, m, batch.max_side_atoms[1])
        alpha, beta = self.weights(left, right, left_valid, right_valid)

        # 对侧只决定权重，汇总时使用本侧未经投影的表示。
        left_pool = (alpha[:, None, :] @ left).squeeze(1)
        right_pool = (beta[:, None, :] @ right).squeeze(1)
        return torch.cat((left_pool, right_pool), dim=-1)
