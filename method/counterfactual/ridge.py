"""固定随机特征的岭回归。只替换一行训练特征，精确更新同一份 Meta 上的得分。"""

import numpy as np
import torch
from torch.nn import functional as F

from .wl import BINS


def refit_ce(pairs, labels, targets, eye):
    """按完整方案重新拟合岭回归。pairs 为 [方案, Train + Meta, 512]。"""
    train, meta = pairs.split([len(labels), len(targets)], dim=1)
    xt = train.transpose(1, 2)
    factor = torch.linalg.cholesky(xt @ train + eye)
    weights = torch.cholesky_solve(xt @ labels, factor)
    logits = meta @ weights
    return F.cross_entropy(logits.transpose(1, 2), targets.expand(len(pairs), -1),
                           reduction="none").mean(1)


class Ridge:
    def __init__(self, train, labels, meta, targets):
        self.train, self.labels, self.targets = train, labels, targets
        gram = train.T @ train + torch.eye(train.size(1), device=train.device, dtype=train.dtype)
        self.inverse = torch.cholesky_inverse(torch.linalg.cholesky(gram))
        self.weight = self.inverse @ (train.T @ labels)
        logits = meta @ self.weight
        self.loss = F.cross_entropy(logits, targets)
        self.prob = logits.softmax(1)
        self.right = self.inverse @ meta.T
        old = train @ self.inverse
        self.denom = 1 - (old * train).sum(1, keepdim=True)
        self.residual = (labels - train @ self.weight) / self.denom
        self.fused = None
        if train.is_cuda and torch.version.cuda and labels.size(1) == 65:
            try:
                from .meta_ce import cuda_changes
            except ImportError:
                pass  # 没安装 Triton 时沿用下面的 PyTorch 公式。
            else:
                self.fused = cuda_changes
                self.prob = self.prob.float()
                self.original = (old @ meta.T).float()

    def changes(self, indices, new):
        """每个替换都从同一份原解出发，先减旧行、再加新行（两次 Sherman–Morrison）。"""
        old = self.train[indices]
        residual = self.residual[indices]
        projected = new @ self.inverse
        cross = (projected * old).sum(1, keepdim=True)
        scale = cross / self.denom[indices]
        b = (self.labels[indices] - new @ self.weight + cross * residual) / (
            1 + (projected * new).sum(1, keepdim=True) + cross * scale
        )
        a = scale * b - residual
        # 每行试切的 Meta logits 只变了两个外积，不构造逐动作的 512×512 逆矩阵。
        s = new @ self.right
        if self.fused:
            return self.fused(self.prob, self.targets, self.original[indices], s.float(), a.float(), b.float())
        r = old @ self.right
        if new.is_cuda:
            # 求解和最终归约始终双精度。差值公式避免两个接近的 CE 直接相减。
            r, s, a, b = r.float(), s.float(), a.float(), b.float()
        delta = r[:, :, None] * a[:, None, :]
        delta.addcmul_(s[:, :, None], b[:, None, :])
        truth = delta.gather(2, self.targets[None, :, None].expand(len(new), -1, 1)).squeeze(2)
        # CE(z+d,y) - CE(z,y) = log(1 + sum_c p_c (exp(d_c)-1)) - d_y
        correction = delta.expm1_().mul_(self.prob.to(delta.dtype)).sum(2).log1p_()
        return (correction - truth).mean(1, dtype=torch.float64)


class Proxy:
    def __init__(self, device):
        projection = np.random.default_rng(42).standard_normal((2, BINS, 512)) / np.sqrt(512)
        self.projection = torch.as_tensor(np.hstack(projection), device=device)

    def project(self, graphs, keys):
        """按 (分子编号, 已切键掩码) 计算分子放在左侧或右侧时的投影。"""
        parts = []
        for batch in keys.split(1024):
            hist = graphs.counts(*batch.T).double()
            parts.append(F.normalize(hist) @ self.projection)
        return torch.cat(parts)

    def features(self, states, pair, final):
        """重复出现的单分子切法只投影一次。左右两块 P 实现有序拼接后的一次投影。"""
        drugs = states.drugs[pair]
        masks = states.split(pair, final)
        keys, inverse = np.unique(np.stack((drugs.ravel(), masks.ravel()), axis=1),
                                  axis=0, return_inverse=True)
        device = self.projection.device
        projected = self.project(states.graphs, torch.as_tensor(keys, device=device))
        ref = torch.as_tensor(inverse.reshape(-1, 2), device=device)
        return (projected[ref[:, 0], :512] + projected[ref[:, 1], 512:]).relu_()

    @torch.no_grad()
    def evaluate(self, train, meta, labels, targets, trace, meta_final, trials):
        """一次拟合主路径，按终点去重。每种试切始终独立替换原 Train 中的一行。"""
        device = self.projection.device
        x = self.features(train, np.arange(len(trace.final)), trace.final)
        v = self.features(meta, np.arange(len(meta_final)), meta_final)
        ridge = Ridge(x, labels, v, targets)
        row = trace.pair[trials.state]
        unique, inverse = np.unique(np.stack((row, trials.final), axis=1), axis=0, return_inverse=True)
        changed = np.flatnonzero(unique[:, 1] != trace.final[unique[:, 0]])
        delta = torch.zeros(len(unique), device=device, dtype=torch.float64)
        # 限制峰值显存，同时保留所有训练药对、动作和 Meta 评分样本。
        for start in range(0, len(changed), 32768):
            index = changed[start:start + 32768]
            pair, final = unique[index].T
            replacements = self.features(train, pair, final)
            ids = torch.as_tensor(pair, device=device)
            chunk = 1024 if ridge.fused else 256
            changes = [ridge.changes(i, u) for i, u in zip(ids.split(chunk), replacements.split(chunk))]
            delta[torch.as_tensor(index, device=device)] = torch.cat(changes)
        if not torch.isfinite(delta).all() or not torch.isfinite(ridge.loss):
            raise FloatingPointError("代理预测器的 Meta 损失或切分收益非有限")
        losses = delta[torch.as_tensor(inverse.reshape(-1), device=device)]
        state = torch.as_tensor(trials.state, device=device)
        action = torch.as_tensor(trials.action, device=device)
        returns = x.new_zeros((len(trace.pair), len(train.bits)))
        # 每个状态的第一项均为 STOP。与主路径相比的两份损失变化相减，公共项抵消。
        returns[state, action] = losses[action == 0][state] - losses
        return ridge.loss.item(), returns.float()
