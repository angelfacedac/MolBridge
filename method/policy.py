"""药对条件下的桥边打分，以及逐步切分和单桥切分两种策略。"""

from collections.abc import Iterator
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .data import ATOM_DIM, DrugPairBatch
from .model import GraphRefinementBlock, PairGraph, atom_encoder, multiscale_features


class BridgeInputs(NamedTuple):
    """并行路径只需引用原药对的分界和候选桥边。"""
    left_lengths: Tensor
    bridges: Tensor


class Rollout(NamedTuple):
    graph: PairGraph
    removed: Tensor    # [药对数, 候选数]，与 batch.bridges 一一对应。
    log_prob: Tensor   # 每个药对整条路径的对数概率，含主动停止。


class PolicyStep(NamedTuple):
    graph: PairGraph   # 本步执行后的图。
    removed: Tensor    # 截至本步累计删除的桥边。
    log_prob: Tensor   # 仅本步动作的对数概率。
    active: Tensor     # 本步做了决策的药对，包括主动 STOP，不含此前已结束的行。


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

    def encode(self, batch: DrugPairBatch | BridgeInputs, graph: PairGraph) -> tuple[Tensor, Tensor, Tensor]:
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

    def __init__(self, max_cuts: int | None = 4, hidden_dim: int = 64, ffn_dim: int = 256, num_layers: int = 2):
        super().__init__(hidden_dim, ffn_dim, num_layers)
        if max_cuts is not None and (type(max_cuts) is not int or max_cuts < 1):
            raise ValueError("删边上限必须是正整数或 null")
        self.max_cuts = max_cuts
        self.stop = scoring_mlp(2 * hidden_dim + 1, hidden_dim)

    def scores(self, batch: DrugPairBatch | BridgeInputs, graph: PairGraph, step: int) -> tuple[Tensor, Tensor]:
        g_a, g_b, edge_logits = self.encode(batch, graph)
        if self.max_cuts is None:
            # /12 的每个活跃药对都已删 step 条，分母只数该药对两侧的初始桥边。
            total = (batch.bridges[:, :, 0] >= 0).sum(1, keepdim=True)
            progress = (step / total.clamp_min(1)).masked_fill(total <= step, 0)
        else:
            progress = g_a.new_full((len(g_a), 1), step / self.max_cuts)
        stop_input = torch.cat((g_a + g_b, (g_a - g_b).abs(), progress), dim=-1)
        stop_logits = self.stop(stop_input).squeeze(-1)
        return stop_logits, edge_logits

    def _scores_from_mask(self, batch, full, removed, step):
        current = cut_bridges(full, batch.bridges, removed)
        return self.scores(batch, current, step)

    def choose_action(self, stop_logits: Tensor, edge_logits: Tensor, active: Tensor, sample: bool,
                      generator: torch.Generator | None = None):
        """先用独立的停止概率做决定，再在两侧剩余桥边中选一条。"""
        # 已结束的行不计入路径，给它们有限占位值，避免对全 -inf 做归一化。
        edge_logits = edge_logits.masked_fill(~active[:, None], 0)
        edge_log_prob = F.log_softmax(edge_logits, dim=1)
        if sample:
            draw = torch.rand(stop_logits.shape, device=stop_logits.device, dtype=stop_logits.dtype, generator=generator)
            stop = draw < stop_logits.sigmoid()
            choice = torch.multinomial(edge_log_prob.exp(), 1, generator=generator)
        else:
            stop = stop_logits >= 0
            choice = edge_logits.argmax(dim=1, keepdim=True)
        cut_log_prob = F.logsigmoid(-stop_logits) + edge_log_prob.gather(1, choice).squeeze(1)
        return stop, choice, torch.where(stop, F.logsigmoid(stop_logits), cut_log_prob)

    def steps(self, batch: DrugPairBatch, graph: PairGraph, *, sample: bool,
              generator: torch.Generator | None = None) -> Iterator[PolicyStep]:
        """训练和推理共用同一套动作规则，逐步返回切分结果供 /9 评分。"""
        valid = batch.bridges[:, :, 0] >= 0
        removed = torch.zeros_like(valid)
        active = valid.any(dim=1)
        current = graph
        limit = valid.size(1) if self.max_cuts is None else min(self.max_cuts, valid.size(1))
        for step in range(limit):
            if not active.any():
                break
            if self.max_cuts is None and torch.is_grad_enabled():
                # 长路径只保存原图和各步的删边掩码，反传时重算打分，不重复采样动作。
                stop_logits, edge_logits = checkpoint(
                    self._scores_from_mask, batch, graph, removed, step, use_reentrant=False, preserve_rng_state=False,
                )
            else:
                stop_logits, edge_logits = self.scores(batch, current, step)
            edge_logits = edge_logits.masked_fill(~valid | removed, -torch.inf)
            stop, choice, action_log_prob = self.choose_action(stop_logits, edge_logits, active, sample, generator)

            # 主动停止计入路径概率。无桥可删或达到上限属于强制结束，无额外动作。
            take = active & ~stop
            removed = removed | torch.zeros_like(removed).scatter_(1, choice, take[:, None])
            current = cut_bridges(graph, batch.bridges, removed)
            yield PolicyStep(current, removed, torch.where(active, action_log_prob, 0.0), active)
            active = take & (valid & ~removed).any(dim=1)

    def forward(self, batch: DrugPairBatch, graph: PairGraph, *, sample: bool = False,
                generator: torch.Generator | None = None) -> Rollout:
        """只需要最终图时，累计整条路径的对数概率。默认贪心。"""
        removed = torch.zeros_like(batch.bridges[:, :, 0], dtype=torch.bool)
        log_prob = graph.features.new_zeros(len(removed))
        for step in self.steps(batch, graph, sample=sample, generator=generator):
            graph, removed = step.graph, step.removed
            log_prob = log_prob + step.log_prob
        return Rollout(graph, removed, log_prob)


class UnifiedBridgePolicy(BridgePolicy):
    """OPT-004/5 起，STOP 与两侧剩余桥边共享一个动作分布。"""

    @staticmethod
    def action_logits(stop_logits: Tensor, edge_logits: Tensor) -> Tensor:
        """第 0 列为 STOP，不可选的桥边得分已置为 -inf。"""
        return torch.cat((stop_logits[:, None], edge_logits), dim=1)

    def choose_action(self, stop_logits: Tensor, edge_logits: Tensor, active: Tensor, sample: bool,
                      generator: torch.Generator | None = None):
        # 已结束的药对只保留 STOP，贪心时并列最高也优先停止。
        edge_logits = edge_logits.masked_fill(~active[:, None], -torch.inf)
        logits = self.action_logits(stop_logits, edge_logits)
        log_probs = F.log_softmax(logits, dim=1)
        if sample:
            action = torch.multinomial(log_probs.exp(), 1, generator=generator)
        else:
            action = logits.argmax(dim=1, keepdim=True)
        selected = log_probs.gather(1, action).squeeze(1)
        # 动作 1 对应第 0 条桥边。停止行只需要一个合法的占位下标，不会执行切分。
        stop = action.squeeze(1) == 0
        choice = (action - 1).clamp_min(0)
        return stop, choice, selected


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
