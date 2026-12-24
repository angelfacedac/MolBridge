"""OPT-004/9：沿一条采样路径逐步评分，用折扣累计收益更新策略。"""

import torch
from torch import Tensor

from .data import DrugPairBatch
from .metrics import batch_loss
from .model import MolBridge, assemble_pair
from .policy import UnifiedBridgePolicy


def discounted_reward_loss(model: MolBridge, policy: UnifiedBridgePolicy, pairs: DrugPairBatch,
                           labels: Tensor, discount: float) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """返回批均策略损失，以及每个药对的最终图收益、删边数和首步累计收益。"""
    full = assemble_pair(pairs)
    with torch.no_grad():
        initial_loss = batch_loss(model(pairs, full), labels, reduction="none")

    trajectory = []
    cuts = torch.zeros_like(labels)
    reward = torch.zeros_like(initial_loss)
    for step in policy.steps(pairs, full, sample=True):
        with torch.no_grad():
            # STOP 保留当前收益。若整批都停下，直接复用上一步的评分。
            removed = step.removed.sum(1)
            if (removed > cuts).any():
                current_loss = batch_loss(model(pairs, step.graph), labels, reduction="none")
                reward = torch.where(removed > cuts, initial_loss - current_loss, reward)
            cuts = removed
        # 已结束的药对不再获得奖励，否则会把它的最后一次收益重复传给前面的动作。
        trajectory.append((step.log_prob, torch.where(step.active, reward, 0.0)))

    loss, returns = discounted_loss(trajectory, reward, discount)
    return loss, reward, cuts, returns


def discounted_loss(trajectory, reward, discount):
    """按实际动作反向累计折扣收益，/9 和 /10 共用同一 REINFORCE 目标。"""
    returns = torch.zeros_like(reward)
    loss = torch.zeros_like(reward)
    for log_prob, immediate in reversed(trajectory):
        returns = immediate + discount * returns
        loss = loss - returns * log_prob
    return loss.mean(), returns
