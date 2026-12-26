"""每个药对独立选切口。主路径确定整套切法，反事实路径只给当前决策评分。"""

from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .wl import BINS


class CutPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.molecule = nn.Linear(BINS, 64, bias=False)
        self.change = nn.Linear(BINS, 64, bias=False)
        self.score = nn.Sequential(nn.Linear(193, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, counts, after, state, side, progress):
        """每个候选一行，state 指向所属药对，side 指向待切的一侧。"""
        g = self.molecule(F.normalize(counts, dim=-1))
        delta = self.change(after - counts[state, side])
        x = torch.cat((g[state, side], delta, g[state, 1 - side], progress[state, None]), dim=1)
        return self.score(x).squeeze(1)


class Trace(NamedTuple):
    final: np.ndarray          # 每个药对的最终切法，包括原本无候选键的药对
    pair: np.ndarray           # 以下各列按主路径实际访问的决策状态排列
    before: np.ndarray
    depth: np.ndarray
    action: np.ndarray


class Alternatives(NamedTuple):
    state: np.ndarray          # 在 Trace 的决策记录中的位置
    action: np.ndarray         # 0 为 STOP，其余为从 1 起算的候选键编号
    final: np.ndarray          # 选择这个动作并继续采样至停止的切法


class PairStates:
    """左侧的键占低位，右侧紧随其后。批处理只控制内存，不改变回合的范围。"""

    def __init__(self, graphs, rows, batch_size):
        self.graphs = graphs
        self.batch_size = batch_size
        self.drugs = np.array([(graphs.ids[a], graphs.ids[b]) for a, b, _ in rows])
        sizes = graphs.sizes[self.drugs]
        self.left = sizes[:, 0]
        self.size = sizes.sum(1)
        if self.size.max() > 63:
            raise ValueError("单个药对超过 63 条 BRICS 候选键，无法用 int64 表示")
        self.bits = np.r_[0, 1 << np.arange(self.size.max())]
        self.full = np.array([(1 << int(n)) - 1 for n in self.size], dtype=np.int64)

    def split(self, pair, removed):
        width = self.left[pair]
        left = removed & ((1 << width) - 1)
        return np.stack([left, removed >> width], axis=1)

    def legal(self, pair, removed):
        width = self.size[pair].max(initial=0)
        available = self.full[pair] ^ removed
        return (available[:, None] & self.bits[:width + 1]) != 0

    def probabilities(self, policy, pair, removed, depth):
        """主路径、候选续采和梯度重算共用同一个动作分布。"""
        def tensor(x):
            return torch.as_tensor(x, device=self.graphs.device)

        legal = self.legal(pair, removed)
        row, action = np.nonzero(legal)
        side = (action > self.left[pair[row]]).astype(np.int64)
        bits = self.bits[action] >> (side * self.left[pair[row]])
        state, side = tensor(row), tensor(side)
        drugs = tensor(self.drugs[pair])
        masks = tensor(self.split(pair, removed))
        counts = self.graphs.counts(drugs.flatten(), masks.flatten()).view(-1, 2, BINS)
        future = masks[state, side] | tensor(bits)
        after = self.graphs.counts(drugs[state, side], future)
        progress = tensor(depth / np.maximum(self.size[pair], 1)).float()
        scores = policy(counts, after, state, side, progress)
        logits = scores.new_full(legal.shape, -torch.inf)
        logits[:, 0] = 0
        logits[state, tensor(action)] = scores
        return logits.softmax(dim=1)

    @torch.no_grad()
    def choose(self, policy, pair, removed, depth, generator):
        actions = []
        for start in range(0, len(pair), self.batch_size):
            batch = slice(start, start + self.batch_size)
            p = self.probabilities(policy, pair[batch], removed[batch], depth)
            if generator is None:
                actions.append(p.argmax(1))
            else:
                actions.append(torch.multinomial(p, 1, generator=generator).flatten())
        return torch.cat(actions).cpu().numpy()

    def rollout(self, policy, generator=None):
        """没有随机数生成器时，供 Meta 及最终 MGRM 做贪心切分。"""
        final = np.zeros_like(self.full)
        active = np.flatnonzero(self.full)
        records = []
        while len(active):
            before = final[active]
            depth = len(records)
            action = self.choose(policy, active, before, depth, generator)
            records.append((active, before, np.full_like(active, depth), action))
            final[active] |= self.bits[action]
            active = active[(action != 0) & (final[active] != self.full[active])]
        if not records:
            empty = np.empty(0, dtype=np.int64)
            return Trace(final, empty, empty, empty, empty)
        return Trace(final, *(np.concatenate(col) for col in zip(*records)))

    def alternatives(self, policy, trace, generator):
        legal = self.legal(trace.pair, trace.before)
        legal[:, 0] = True
        state, action = np.nonzero(legal)
        pair = trace.pair[state]
        final = trace.before[state] | self.bits[action]
        taken = action == trace.action[state]
        final[taken] = trace.final[pair[taken]]
        # 只续采未被选中的切口。STOP 保留此前切法，反事实路径不再递归分叉。
        pending = np.flatnonzero(~taken & (action != 0) & (final != self.full[pair]))
        starts = trace.depth[state[pending]] + 1
        active = np.empty(0, dtype=np.int64)
        for depth in range(1, self.size.max()):
            # 起点按主路径深度有序，同一深度的新旧分支可以一起打分。
            lo, hi = np.searchsorted(starts, (depth, depth + 1))
            active = np.concatenate((active, pending[lo:hi]))
            if not len(active):
                continue
            ids = pair[active]
            choice = self.choose(policy, ids, final[active], depth, generator)
            final[active] |= self.bits[choice]
            active = active[(choice != 0) & (final[active] != self.full[ids])]
        return Alternatives(state, action, final)


def policy_loss(probabilities, returns):
    """已经枚举所有动作，按动作概率加权，无需再对选中动作取对数。"""
    baseline = (probabilities * returns).sum(1, keepdim=True)
    advantage = (returns - baseline).detach()
    return -(probabilities * advantage).sum()


def update_policy(policy, optimizer, states, trace, returns):
    """整个回合只更新一次，避免分批后的决策概率与采样时不一致。"""
    optimizer.zero_grad(set_to_none=True)
    for start in range(0, len(trace.pair), states.batch_size):
        batch = slice(start, start + states.batch_size)
        p = states.probabilities(policy, trace.pair[batch], trace.before[batch], trace.depth[batch])
        loss = policy_loss(p, returns[batch, :p.size(1)]) / len(trace.final)
        loss.backward()
    if not len(trace.pair):
        raise ValueError("Train 没有可切的 BRICS 键，无法学习策略")
    norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), float("inf"), error_if_nonfinite=True)
    optimizer.step()
    return norm.item()
