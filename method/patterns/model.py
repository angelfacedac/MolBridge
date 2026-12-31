"""有序模式奖励模型。只向 MLP 提供两个子结构的 ECFP6 计数。"""

import torch
from torch import nn

from .data import CLASSES
from .structures import FP_SIZE


class PatternReward(nn.Module):
    def __init__(self, hidden_dims, dropout):
        super().__init__()
        first, second = hidden_dims
        self.mlp = nn.Sequential(
            nn.Linear(2 * FP_SIZE, first), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(first, second), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(second, CLASSES),
        )

    def forward(self, fingerprints):
        """输入 [batch, 2, 2048]，保持 drug1、drug2 的顺序，输出未归一化分数。"""
        return self.mlp(fingerprints.flatten(1))


def load_reward(path, device="cpu", *, source=None):
    """加载独立可用的冻结模型。调用 model(x).softmax(-1) 获得事件分布。"""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if source is not None and state["source"] != source:
        raise ValueError(f"{path} 与当前数据、划分或特征版本不一致")
    model = PatternReward(**state["config"]["model"])
    model.load_state_dict(state.pop("model"))
    return model.to(device).eval().requires_grad_(False), state
