"""OPT-004/16 在全切的 BRICS 图上，按固定顺序决定每一类原始键是否接回。"""

from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F

from .ridge import Proxy


def rule_order(graphs, train):
    """按每条规则在 Train 覆盖的不同药物数降序排列，同数时按三元组升序。"""
    coverage = Counter()
    for drug in {s for row in train for s in row[:2]}:
        coverage.update(set(graphs.edge_rules[drug]))
    if not coverage:
        raise ValueError("Train 没有可供决策的 BRICS 规则")
    return sorted(coverage, key=lambda r: (-coverage[r], r))


class RulePolicy(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.register_buffer("steps", torch.eye(size), persistent=False)
        self.score = nn.Sequential(nn.Linear(2 * size, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, state, step=None):
        """状态为 -1 保持切断、0 尚未决定、+1 接回。只输出当前规则的接回概率。"""
        identity = (self.steps if step is None else self.steps[step]).expand_as(state)
        return self.score(torch.cat((state, identity), dim=-1)).squeeze(-1).sigmoid()

    @torch.no_grad()
    def greedy(self):
        state = self.steps.new_zeros(len(self.steps))
        for t in range(len(state)):
            state[t] = 2 * (self(state, t) >= 0.5).float() - 1
        return state > 0

    @torch.no_grad()
    def sample(self, paths, generator):
        """[K, 1+R, R]。第 0 列为主路径，第 t+1 列仅在第 t 步从主路径分叉。"""
        size = len(self.steps)
        states = self.steps.new_zeros(paths, 1 + size, size)
        for t in range(size):
            # 主路径和已经分叉的路径分别按当前状态续采。新分支不再产生分支。
            active = states[:, :t + 1]
            p = self(active, t)
            active[:, :, t] = 2 * torch.bernoulli(p, generator=generator) - 1
            states[:, t + 1, :t] = states[:, 0, :t]
            states[:, t + 1, t] = -states[:, 0, t]
        return states > 0

    def loss(self, main, losses):
        """只在 K 条主路径的访问状态上计算梯度，当前步及以后的动作均不可见。"""
        prefix = (2 * main.float() - 1)[:, None, :] * torch.ones_like(self.steps).tril(-1)
        p = self(prefix)
        # 主路径接回时，另一支的 CE 减主路径 CE；主路径保持切断时，符号相反。
        difference = losses[:, 1:] - losses[:, :1]
        gain = torch.where(main, difference, -difference)
        return -(p * gain.detach()).sum(1).mean()


class RuleScorer:
    """每套规则同时切分 Train 和 Meta，用 /15 的固定投影和新的岭回归计算终局 CE。"""

    def __init__(self, graphs, train, meta, classes):
        self.graphs = graphs
        self.order = rule_order(graphs, train)
        self.proxy = Proxy(graphs.device)
        ids = {r: i for i, r in enumerate(self.order)}
        # Train 未见的键型保持切断。额外一位表示该默认动作，补位键的位权为零。
        width = max(map(len, graphs.edge_rules.values()))
        if width > 63:
            raise ValueError("每种药最多支持 63 个 BRICS 候选键")
        index = torch.zeros((len(graphs.ids), width), dtype=torch.long)
        bits = torch.zeros_like(index)
        for drug, i in graphs.ids.items():
            rules = graphs.edge_rules[drug]
            index[i, :len(rules)] = torch.tensor([ids.get(r, len(ids)) for r in rules], dtype=torch.long)
            bits[i, :len(rules)] = 1 << torch.arange(len(rules))
        self.index = index.to(graphs.device)
        self.bits = bits.to(graphs.device)
        self.drugs = torch.arange(len(graphs.ids), device=graphs.device)
        rows = train + meta
        self.left, self.right = torch.tensor([(graphs.ids[a], graphs.ids[b]) for a, b, _ in rows],
                                             device=graphs.device).T
        labels = torch.tensor([r.label for r in rows], device=graphs.device)
        self.labels = F.one_hot(labels[:len(train)], classes).double()
        self.targets = labels[len(train):]
        self.eye = torch.eye(512, dtype=torch.double, device=graphs.device)

    def _cut_edges(self, actions):
        cut = F.pad(~actions, (0, 1), value=True)
        return cut[:, self.index] * self.bits

    def removed(self, actions):
        """全局接回决定 [路径, 规则] 转为每个分子的局部已切键位掩码。"""
        return self._cut_edges(actions).sum(-1)

    def mean_cuts(self, restore):
        counts = self._cut_edges(restore[None])[0].count_nonzero(dim=1)
        pairs = (counts[self.left] + counts[self.right]).double()
        return pairs[:len(self.labels)].mean().item(), pairs[len(self.labels):].mean().item()

    def _score_batch(self, actions):
        masks = self.removed(actions)
        keys = torch.stack((self.drugs.expand_as(masks), masks), dim=-1)
        projected = self.proxy.project(self.graphs, keys.flatten(0, 1)).view(*masks.shape, -1)
        first, second = projected.chunk(2, dim=-1)
        pairs = (first[:, self.left] + second[:, self.right]).relu_()
        train = pairs[:, :len(self.labels)]
        meta = pairs[:, len(self.labels):]
        # 一条规则会同时改变许多行，不能复用 /15 的单行更新。
        xt = train.transpose(1, 2)
        factor = torch.linalg.cholesky(xt @ train + self.eye)
        weights = torch.cholesky_solve(xt @ self.labels, factor)
        logits = meta @ weights
        return F.cross_entropy(logits.transpose(1, 2), self.targets.expand(len(actions), -1),
                               reduction="none").mean(1)

    @torch.no_grad()
    def __call__(self, actions):
        # 分块限制 26,056 个药对特征所占的内存，保留每条路径的全部样本。
        batch = 4 if actions.is_cuda else 1
        parts = [self._score_batch(x) for x in actions.flatten(0, -2).split(batch)]
        losses = torch.cat(parts).reshape(actions.shape[:-1])
        if not torch.isfinite(losses).all():
            raise FloatingPointError("全局规则的 Meta 交叉熵非有限")
        return losses
