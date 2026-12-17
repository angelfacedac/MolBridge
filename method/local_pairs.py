"""INV-004/OPT-001/1：每对子结构独立分类，训练逐对监督，推理逐类汇总。"""

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint

from .data import DrugPairBatch
from .model import MolBridge


RULES = ("A", "B", "C", "D")


def training_log_prior(labels: list[int], num_classes: int) -> Tensor:
    """先验按本折训练集中的药对计数，不能按子结构配对数加权。"""
    counts = torch.bincount(torch.tensor(labels, dtype=torch.long), minlength=num_classes)
    if len(counts) != num_classes or (counts == 0).any():
        raise ValueError("训练集必须覆盖全部事件类别，才能计算对数先验")
    return (counts / counts.sum()).log()


def pool_scores(logits: Tensor, valid: Tensor, log_prior: Tensor) -> dict[str, Tensor]:
    """[药对, 局部配对, 类别]。每个类别沿局部配对维独立选 Top-10。"""
    mask = valid.unsqueeze(-1)
    count = mask.sum(dim=1)
    raw_mean = logits.masked_fill(~mask, 0).sum(dim=1) / count
    corrected = F.log_softmax(logits, dim=-1) - log_prior
    corrected_mean = corrected.masked_fill(~mask, 0).sum(dim=1) / count
    # 补位不能参与排名。短序列不足 10 项时只平均真实项。
    k = min(10, logits.size(1))
    top = corrected.masked_fill(~mask, -torch.inf).topk(k, dim=1).values
    keep = torch.arange(k, device=logits.device)[None, :, None] < count[:, None, :]
    top_mean = top.masked_fill(~keep, 0).sum(dim=1) / count.clamp_max(k)
    return {"A": raw_mean, "B": corrected_mean, "C": top[:, 0], "D": top_mean}


def pair_groups(sizes: list[tuple[int, int]], budget: int):
    """按两侧长度分组，限制每块补齐后的配对数。单个超长药对独占一块。"""
    group = []
    rows = cols = 0
    for i in sorted(range(len(sizes)), key=lambda i: (sizes[i][0].bit_length(), sizes[i][1])):
        left, right = sizes[i]
        if group and (len(group) + 1) * max(rows, left) * max(cols, right) > budget:
            yield group
            group = []
            rows = cols = 0
        group.append(i)
        rows, cols = max(rows, left), max(cols, right)
    if group:
        yield group


class LocalPairModel(MolBridge):
    """沿用 OPT-000/4 的编码器和分类头，改为在原子与尺度配对上调用分类器。"""

    def __init__(self, num_classes: int, block_size: int, **kwargs):
        super().__init__(num_classes, **kwargs)
        if self.use_learned_graph or self.pair_readout != "concat":
            raise ValueError("局部配对要求关闭学习图并按输入顺序拼接")
        if block_size < 1 or num_classes < 2:
            raise ValueError("配对分块大小必须为正数，事件类别至少为 2")
        self.block_size = block_size

    def projected_blocks(self, batch: DrugPairBatch):
        states, _, flat_atom = self.encode_scales(batch)
        # 先删补位，按原子、尺度顺序展平，左右分子仍按药对交替排列。
        real = [h.flatten(0, 1).index_select(0, flat_atom) for h in states]
        tokens = torch.stack(real, dim=1).flatten(0, 1)
        bounds = torch.stack((batch.pair_ptr[:-1], batch.split, batch.pair_ptr[1:]), dim=1)
        sizes = [((b - a) * len(states), (c - b) * len(states)) for a, b, c in bounds.tolist()]
        molecules = tokens.split([length for pair in sizes for length in pair])
        first = self.classifier[0]
        wa, wb = first.weight.chunk(2, dim=1)
        for ids in pair_groups(sizes, self.block_size):
            left = pad_sequence([molecules[2 * i] for i in ids], batch_first=True)
            right = pad_sequence([molecules[2 * i + 1] for i in ids], batch_first=True)
            lengths = batch.pair_ptr.new_tensor([sizes[i] for i in ids])
            valid_a = torch.arange(left.size(1), device=left.device) < lengths[:, :1]
            valid_b = torch.arange(right.size(1), device=right.device) < lengths[:, 1:]
            valid = (valid_a[:, :, None] & valid_b[:, None, :]).flatten(1)
            # Linear([a,b]) = a @ wa.T + b @ wb.T + bias，只加一次偏置。
            yield ids, F.linear(left, wa, first.bias), F.linear(right, wb), valid

    def local_logits(self, left: Tensor, right: Tensor) -> Tensor:
        hidden = (left[:, :, None, :] + right[:, None, :, :]).flatten(1, 2)
        return self.classifier[1:](hidden)

    def block_loss(self, left: Tensor, right: Tensor, valid: Tensor, labels: Tensor) -> Tensor:
        logits = self.local_logits(left, right)
        target = labels[:, None].expand_as(valid)
        losses = F.cross_entropy(logits.flatten(0, 1), target.flatten(), reduction="none")
        per_pair = losses.view_as(valid).masked_fill(~valid, 0).sum(dim=1) / valid.sum(dim=1)
        return per_pair.sum()

    def local_loss(self, batch: DrugPairBatch, labels: Tensor) -> Tensor:
        """按药对等权平均。反传时重算块内激活，保留相同的 Dropout 掩码。"""
        total = batch.features.new_zeros(())
        for ids, left, right, valid in self.projected_blocks(batch):
            total = total + checkpoint(self.block_loss, left, right, valid, labels[ids], use_reentrant=False)
        return total / len(labels)

    def forward(self, batch: DrugPairBatch, log_prior: Tensor) -> dict[str, Tensor]:
        """推理时复用同一批局部得分，分块计算 A～D，最后恢复数据集的行顺序。"""
        order, blocks = [], []
        for ids, left, right, valid in self.projected_blocks(batch):
            order.extend(ids)
            blocks.append(pool_scores(self.local_logits(left, right), valid, log_prior))
        restore = batch.pair_ptr.new_tensor(order).argsort()
        return {rule: torch.cat([block[rule] for block in blocks])[restore] for rule in RULES}
