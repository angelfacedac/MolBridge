"""OPT-004/7：在每个访问到的状态下试删所有剩余桥边，只沿采样动作继续。"""

import torch
from torch import Tensor

from .data import DrugPairBatch
from .metrics import batch_loss
from .model import MolBridge, PairGraph, assemble_pair
from .policy import UnifiedBridgePolicy, cut_bridges


@torch.no_grad()
def action_losses(model: MolBridge, pairs: DrugPairBatch, graph: PairGraph, labels: Tensor,
                  current_loss: Tensor, candidates: Tensor) -> Tensor:
    """第 0 列是 STOP 的损失，后续各列对应一条桥。无效位置沿用当前损失，收益为零。"""
    losses = current_loss[:, None].expand(-1, 1 + pairs.bridges.size(1)).clone()
    left_lengths = pairs.left_lengths
    # 每个候选只复制所属药对的当前图。分块大小不超过原批次，避免一次展开所有候选图。
    for chunk in candidates.split(len(labels)):
        rows, edges = chunk.unbind(1)
        i, j = pairs.bridges[rows, edges].unbind(1)
        bonds = graph.bonds.index_select(0, rows)
        k = torch.arange(len(rows), device=rows.device)
        bonds[k, i, j] = 0
        bonds[k, j, i] = 0

        padding = graph.padding.index_select(0, rows)
        flat_atom = (~padding).flatten().nonzero(as_tuple=True)[0]
        trials = PairGraph(graph.features.index_select(0, rows), bonds, padding, flat_atom)
        scores = model.predict_graph(trials, left_lengths[rows])
        losses[rows, edges + 1] = batch_loss(scores, labels[rows], reduction="none")
    return losses


def expected_reward_loss(model: MolBridge, policy: UnifiedBridgePolicy, pairs: DrugPairBatch,
                         labels: Tensor) -> tuple[Tensor, Tensor, Tensor, int]:
    """返回批均策略损失、逐药对采样总收益、实际采样删边数和试删总次数。"""
    current = assemble_pair(pairs)
    with torch.no_grad():
        initial_loss = batch_loss(model(pairs, current), labels, reduction="none")
    current_loss = initial_loss
    available = pairs.bridges[:, :, 0] >= 0
    edge_actions = torch.arange(1, available.size(1) + 1, device=labels.device)
    path_loss = torch.zeros_like(initial_loss)
    sampled_cuts = torch.zeros_like(labels)
    trials = 0

    for step in range(policy.max_cuts):
        candidates = available.nonzero()
        if not len(candidates):
            break
        stop, edges = policy.scores(pairs, current, step)
        logits = policy.action_logits(stop, edges.masked_fill(~available, -torch.inf))
        probs = logits.softmax(dim=1)
        losses = action_losses(model, pairs, current, labels, current_loss, candidates)
        trials += len(candidates)

        # 即使本步抽到 STOP，所有候选的即时收益仍参与策略梯度。已结束行只有 STOP。
        rewards = current_loss[:, None] - losses
        path_loss = path_loss - (probs * rewards).sum(1)
        action = torch.multinomial(probs, 1)
        current_loss = losses.gather(1, action).squeeze(1)
        chosen = action == edge_actions
        sampled_cuts += action.squeeze(1) != 0
        current = cut_bridges(current, pairs.bridges, chosen)
        available = available & ~chosen & (action != 0)

    return path_loss.mean(), initial_loss - current_loss, sampled_cuts, trials
