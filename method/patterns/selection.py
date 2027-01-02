"""INV-005/OPT-002/1 的结构状态和动作分布。策略不读取预测、标签或 ID。"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .structures import FP_SIZE, atom_features, fingerprint


class Molecule:
    def __init__(self, smiles, device):
        positions, centers = atom_features(smiles)
        self.keys = sorted(positions)
        self.atoms = [sorted(positions[key]) for key in self.keys]
        cover = np.zeros((len(self.keys), len(centers)), dtype=np.float32)
        for row, atoms in enumerate(self.atoms):
            cover[row, atoms] = 1
        self.cover = torch.as_tensor(cover, device=device)
        self.centers = torch.as_tensor(centers, device=device)
        self.total = self.centers.sum(0)
        fps = np.stack([fingerprint(key) for key in self.keys])
        self.fps = torch.as_tensor(fps, dtype=torch.float32, device=device)

    def regions(self, used):
        # 对命中位置取并集，避免同一个原子在多条模式中重复计数。
        atoms = (used.float() @ self.cover) > 0
        selected = atoms.float() @ self.centers
        return selected, self.total - selected

    def describe(self, index):
        return {"smarts": self.keys[index], "atoms": self.atoms[index]}


class Candidates:
    """索引 i * n_right + j 表示有序模式 (i, j)，不按训练库过滤。"""

    def __init__(self, left, right):
        self.left, self.right = left, right
        self.width = len(right.keys)
        self.size = len(left.keys) * self.width

    def fingerprints(self, ids):
        return torch.stack((self.left.fps[ids // self.width], self.right.fps[ids % self.width]), 1)

    def blocks(self, block_size=8192):
        for start in range(0, self.size, block_size):
            end = min(self.size, start + block_size)
            ids = torch.arange(start, end, device=self.left.fps.device)
            yield ids

    def regions(self, selected):
        pair_mask = selected.view(len(selected), -1, self.width)
        return torch.cat((
            *self.left.regions(pair_mask.any(2)),
            *self.right.regions(pair_mask.any(1)),
        ), dim=1)

    def state(self, selected, embeddings):
        return torch.cat((self.regions(selected), selected.float() @ embeddings), dim=1)

    def describe(self, index):
        i, j = divmod(index, self.width)
        return {"left": self.left.describe(i), "right": self.right.describe(j)}


class PatternPolicy(nn.Module):
    def __init__(self, *, normalize_candidates=False):
        super().__init__()
        self.normalize_candidates = normalize_candidates
        self.pattern = nn.Sequential(nn.Flatten(), nn.Linear(2 * FP_SIZE, 512),
                                     nn.ReLU(), nn.Linear(512, 128))
        self.state = nn.Sequential(nn.Linear(4 * FP_SIZE + 128, 512),
                                   nn.ReLU(), nn.Linear(512, 128))
        self.score = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1))

    def project(self, left_fps, right_fps):
        """拆开拼接后的第一层，单侧投影只算一次，仍逐对执行 ReLU。"""
        layer = self.pattern[1]
        wa, wb = layer.weight.split(FP_SIZE, dim=1)
        return F.linear(left_fps, wa, layer.bias), F.linear(right_fps, wb)

    def encode(self, pair):
        left, right = self.project(pair.left.fps, pair.right.fps)
        blocks = []
        for ids in pair.blocks():
            hidden = left[ids // pair.width] + right[ids % pair.width]
            blocks.append(self.pattern[3](hidden.relu()))
        return torch.cat(blocks)

    def action_keys(self, embeddings):
        """当前药对各模式对动作打分的线性贡献，所有采样分支共用。"""
        return F.linear(embeddings, self.score[0].weight[:, 128:])

    def forward(self, pair, embeddings, selected, *, keys=None):
        """每行一个状态。第 0 列是 STOP，后面依次是模式 0 到 N-1。"""
        state = self.state(pair.state(selected, embeddings))
        # D([u,h]) 的线性部分同样拆开。第 0 列始终保留固定 0 分的 STOP。
        layer = self.score[0]
        context = F.linear(state, layer.weight[:, :128], layer.bias)
        if keys is None:
            keys = self.action_keys(embeddings)
        scores = []
        for block in keys.split(max(1, 65536 // len(selected))):
            hidden = context[:, None] + block[None]
            scores.append(self.score[2](hidden.relu()).squeeze(-1))
        logits = torch.cat(scores, dim=1).masked_fill(selected, -torch.inf)
        if self.normalize_candidates:
            # 可选。消除同分模式数量对继续选择总概率的影响，训练与贪心使用同一组得分。
            remaining = (~selected).sum(1, keepdim=True).clamp_min(1)
            logits = logits - remaining.float().log()
        stop = logits.new_zeros((len(state), 1))
        return torch.cat((stop, logits), dim=1)
