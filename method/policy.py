"""药对条件下的桥边打分，以及逐步切分和单桥切分两种策略。"""

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .data import ATOM_DIM, DrugPairBatch
from .model import GraphRefinementBlock, PairGraph, atom_encoder, multiscale_features


class Rollout(NamedTuple):
    graph: PairGraph
    removed: Tensor    # [药对数, 候选数]，与 batch.bridges 一一对应。
    log_prob: Tensor   # 每个药对整条路径的对数概率，含主动停止。


def cut_bridges(graph: PairGraph, bridges: Tensor, removed: Tensor) -> PairGraph:
    """只屏蔽所选键的两个方向，保留原图供奖励和随机对照复用。"""
    width = graph.bonds.size(1)
    # 补位指向 (0, 0)，对应的 removed 恒为 False。真实桥边不可能是自环。
    i, j = bridges.clamp_min(0).unbind(dim=-1)
    cut = torch.zeros_like(graph.bonds, dtype=torch.bool)
    cut.flatten(1).scatter_(1, i * width + j, removed)
    return graph._replace(bonds=graph.bonds.masked_fill(cut | cut.transpose(1, 2), 0))


def scoring_mlp(input_dim: int, hidden_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))


class BridgeScorer(nn.Module):
    """两种策略共用打分方式。每条桥边只看两端原子和对侧分子。"""

    def __init__(self, hidden_dim: int = 64, ffn_dim: int = 256, num_layers: int = 2):
        super().__init__()
        if any(type(n) is not int or n < 1 for n in (hidden_dim, ffn_dim, num_layers)):
            raise ValueError("策略的隐藏维度和层数必须是正整数")
        self.atom_encoder = atom_encoder(ATOM_DIM, hidden_dim, dropout=0.0)
        self.blocks = nn.ModuleList(
            GraphRefinementBlock(hidden_dim, ffn_dim, dropout=0.0) for _ in range(num_layers)
        )
        self.edge = scoring_mlp(3 * hidden_dim, hidden_dim)

    def encode(self, batch: DrugPairBatch, graph: PairGraph) -> tuple[Tensor, Tensor, Tensor]:
        atoms = multiscale_features(self.atom_encoder(graph.features), graph.bonds, self.blocks, graph.flat_atom)
        split = batch.left_lengths[:, None]
        left = torch.arange(atoms.size(1), device=atoms.device) < split
        right = ~left & ~graph.padding
        g_a = atoms.masked_fill(~left.unsqueeze(-1), 0).sum(1) / split
        g_b = atoms.masked_fill(~right.unsqueeze(-1), 0).sum(1) / right.sum(1, keepdim=True)

        rows = torch.arange(len(atoms), device=atoms.device)[:, None]
        i, j = batch.bridges.clamp_min(0).unbind(dim=-1)
        h_i, h_j = atoms[rows, i], atoms[rows, j]
        other = torch.where((i < split).unsqueeze(-1), g_b[:, None], g_a[:, None])
        edge_input = torch.cat((h_i + h_j, (h_i - h_j).abs(), other), dim=-1)
        return g_a, g_b, self.edge(edge_input).squeeze(-1)


class BridgePolicy(BridgeScorer):
    """OPT-004/1：每步先选择是否停止，继续时再选一条边。"""

    def __init__(self, max_cuts: int = 4, hidden_dim: int = 64, ffn_dim: int = 256, num_layers: int = 2):
        super().__init__(hidden_dim, ffn_dim, num_layers)
        if type(max_cuts) is not int or max_cuts < 1:
            raise ValueError("删边上限必须是正整数")
        self.max_cuts = max_cuts
        self.stop = scoring_mlp(2 * hidden_dim + 1, hidden_dim)

    def scores(self, batch: DrugPairBatch, graph: PairGraph, step: int) -> tuple[Tensor, Tensor]:
        g_a, g_b, edge_logits = self.encode(batch, graph)
        progress = g_a.new_full((len(g_a), 1), step / self.max_cuts)
        stop_input = torch.cat((g_a + g_b, (g_a - g_b).abs(), progress), dim=-1)
        stop_logits = self.stop(stop_input).squeeze(-1)
        return stop_logits, edge_logits

    def forward(self, batch: DrugPairBatch, graph: PairGraph, *, sample: bool = False) -> Rollout:
        """训练策略时采样，训练预测器和评估时按停止阈值及最高分贪心选边。"""
        valid = batch.bridges[:, :, 0] >= 0
        removed = torch.zeros_like(valid)
        active = valid.any(dim=1)
        log_prob = graph.features.new_zeros(len(active))
        current = graph
        for step in range(min(self.max_cuts, valid.size(1))):
            if not active.any():
                break
            stop_logits, edge_logits = self.scores(batch, current, step)
            # 两侧共用一次 softmax。已结束的行用有限占位值，避免对全 -inf 归一化。
            available = valid & ~removed
            edge_logits = edge_logits.masked_fill(~available, -torch.inf).masked_fill(~active[:, None], 0)
            edge_log_prob = F.log_softmax(edge_logits, dim=1)
            if sample:
                stop = torch.rand_like(stop_logits) < stop_logits.sigmoid()
                choice = torch.multinomial(edge_log_prob.exp(), 1)
            else:
                stop = stop_logits >= 0
                choice = edge_logits.argmax(dim=1, keepdim=True)

            # 主动停止计入路径概率。无桥可删或达到上限属于强制结束，无额外动作。
            cut_log_prob = F.logsigmoid(-stop_logits) + edge_log_prob.gather(1, choice).squeeze(1)
            action_log_prob = torch.where(stop, F.logsigmoid(stop_logits), cut_log_prob)
            log_prob = log_prob + torch.where(active, action_log_prob, 0.0)
            take = active & ~stop
            removed = removed | torch.zeros_like(removed).scatter_(1, choice, take[:, None])
            current = cut_bridges(graph, batch.bridges, removed)
            active = take & (valid & ~removed).any(dim=1)
        return Rollout(current, removed, log_prob)


def soften_bridges(graph: PairGraph, bridges: Tensor, probabilities: Tensor) -> PairGraph:
    """每条无向桥边在两个方向都减去同一个 p，保留从分类损失到 p 的梯度。"""
    width = graph.bonds.size(1)
    i, j = bridges.clamp_min(0).unbind(dim=-1)
    # 补位的概率为 0。用加法累积到 (0, 0)，自环不变。
    reduction = torch.zeros_like(graph.bonds)
    reduction.flatten(1).scatter_add_(1, i * width + j, probabilities)
    return graph._replace(bonds=graph.bonds - reduction - reduction.transpose(1, 2))


class SingleBridgePolicy(BridgeScorer):
    """OPT-004/2：两侧桥边共用一个分布，预训练时软削弱，强化学习时只切一条。"""

    def log_probs(self, batch: DrugPairBatch, graph: PairGraph) -> Tensor:
        valid = batch.bridges[:, :, 0] >= 0
        if valid.size(1) == 0:
            return graph.features.new_empty(valid.shape)
        _, _, logits = self.encode(batch, graph)
        # 无桥的行不参与归一化。先避免整行 -inf，再将所有补位概率置零。
        logits = logits.masked_fill(~valid, -torch.inf).masked_fill(~valid.any(1, keepdim=True), 0)
        return F.log_softmax(logits, dim=1).masked_fill(~valid, -torch.inf)

    def soft_graph(self, batch: DrugPairBatch, graph: PairGraph) -> PairGraph:
        return soften_bridges(graph, batch.bridges, self.log_probs(batch, graph).exp())

    def forward(self, batch: DrugPairBatch, graph: PairGraph, *, sample: bool = False) -> Rollout:
        log_p = self.log_probs(batch, graph)
        valid = batch.bridges[:, :, 0] >= 0
        if valid.size(1) == 0:
            return Rollout(graph, valid, graph.features.new_zeros(len(valid)))

        # 无桥行临时给采样器非零权重，随后清空其动作和对数概率。
        active = valid.any(1, keepdim=True)
        if sample:
            choice = torch.multinomial(log_p.exp().masked_fill(~active, 1), 1)
        else:
            choice = log_p.argmax(dim=1, keepdim=True)
        removed = torch.zeros_like(valid).scatter_(1, choice, active)
        selected = log_p.gather(1, choice).masked_fill(~active, 0).squeeze(1)
        return Rollout(cut_bridges(graph, batch.bridges, removed), removed, selected)
