"""INV-004/OPT-001/1：每对子结构独立分类，训练逐对监督，推理逐类汇总。"""

from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F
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


def pool_scores(logits: Tensor, counts: list[int], log_prior: Tensor, rules=RULES) -> dict[str, Tensor]:
    """每个药对各自聚合，Top-10 沿真实配对维度逐类选择。"""
    scores = {}
    if "A" in rules:
        scores["A"] = torch.stack([z.mean(0) for z in logits.split(counts)])
    if any(rule in rules for rule in "BCD"):
        corrected = (F.log_softmax(logits, dim=-1) - log_prior).split(counts)
        if "B" in rules:
            scores["B"] = torch.stack([z.mean(0) for z in corrected])
        if "D" in rules:
            top = [z.topk(min(10, len(z)), dim=0).values for z in corrected]
            scores["D"] = torch.stack([z.mean(0) for z in top])
            if "C" in rules:
                scores["C"] = torch.stack([z[0] for z in top])
        elif "C" in rules:
            scores["C"] = torch.stack([z.amax(0) for z in corrected])
    return scores


def pair_blocks(counts: list[int], budget: int):
    """按真实局部配对数切块。一个药对始终完整，超长药对独占一块。"""
    start = total = 0
    for i, count in enumerate(counts):
        if i > start and total + count > budget:
            yield slice(start, i)
            start, total = i, 0
        total += count
    if start < len(counts):
        yield slice(start, len(counts))


class PairBlock(NamedTuple):
    """每个药对左右两侧的局部向量数，以及它们组合后的配对数。"""
    left: list[int]
    right: list[int]
    counts: list[int]
    num_pairs: Tensor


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
        # [真实原子数, 尺度数, 隐藏维度]。两个分子分别沿化学键传播。
        atoms = torch.stack([h.flatten(0, 1).index_select(0, flat_atom) for h in states], dim=1)
        sizes = torch.stack((batch.split - batch.pair_ptr[:-1], batch.pair_ptr[1:] - batch.split), dim=1)
        lengths = sizes.tolist()
        scales = len(states)
        counts = [n * m * scales * scales for n, m in lengths]
        blocks = list(pair_blocks(counts, self.block_size))

        # 原子原先按左、右交替存放。提取同侧原子，各投影一次，偏置只加在左侧。
        n, m = sizes.unbind(1)
        num_left = sum(a for a, _ in lengths)
        num_right = len(atoms) - num_left
        left_ids = torch.arange(num_left, device=atoms.device)
        left_ids += (m.cumsum(0) - m).repeat_interleave(n, output_size=num_left)
        right_ids = torch.arange(num_right, device=atoms.device)
        right_ids += n.cumsum(0).repeat_interleave(m, output_size=num_right)
        first = self.classifier[0]
        wa, wb = first.weight.chunk(2, dim=1)
        left = F.linear(atoms.index_select(0, left_ids), wa, first.bias)
        right = F.linear(atoms.index_select(0, right_ids), wb)
        left_blocks = left.split([sum(a for a, _ in lengths[group]) for group in blocks])
        right_blocks = right.split([sum(b for _, b in lengths[group]) for group in blocks])
        num_pairs = n * m * scales * scales
        for group, a, b in zip(blocks, left_blocks, right_blocks, strict=True):
            left_sizes = [x * scales for x, _ in lengths[group]]
            right_sizes = [y * scales for _, y in lengths[group]]
            yield group, a, b, PairBlock(left_sizes, right_sizes, counts[group], num_pairs[group])

    def local_logits(self, left: Tensor, right: Tensor, block: PairBlock) -> Tensor:
        # 每个药对内部广播，反传时按原张量维度求和，避免重复索引的并行写入。
        a = left.flatten(0, 1).split(block.left)
        b = right.flatten(0, 1).split(block.right)
        hidden = torch.cat([(x[:, None, :] + y[None, :, :]).flatten(0, 1)
                            for x, y in zip(a, b, strict=True)])
        return self.classifier[1:](hidden)

    def block_loss(self, left: Tensor, right: Tensor, block: PairBlock, labels: Tensor) -> Tensor:
        logits = self.local_logits(left, right, block)
        owner = torch.arange(len(labels), device=labels.device).repeat_interleave(
            block.num_pairs, output_size=len(logits)
        )
        losses = F.cross_entropy(logits, labels[owner], reduction="none")
        # 一个药对的所有局部配对的权重之和为 1。
        return (losses / block.num_pairs[owner]).sum()

    def local_loss(self, batch: DrugPairBatch, labels: Tensor) -> Tensor:
        """保留可单独求导的损失接口，用于数值对照。训练入口直接调用 backward_local_loss。"""
        total = batch.features.new_zeros(())
        for group, left, right, block in self.projected_blocks(batch):
            total = total + checkpoint(self.block_loss, left, right, block, labels[group], use_reentrant=False)
        return total / len(labels)

    def backward_local_loss(self, batch: DrugPairBatch, labels: Tensor) -> Tensor:
        """一次训练批次的损失和反传。调用前清梯度，调用后统一裁剪、更新一次。"""
        head = tuple(self.classifier[1:].parameters())
        projections, upstream, head_grads = [], [], []
        total = batch.features.new_zeros(())
        for group, left, right, block in self.projected_blocks(batch):
            # 梯度只算到两侧投影为止。块内激活随即释放，后面无需再跑分类头。
            loss = self.block_loss(left, right, block, labels[group])
            total = total + loss.detach()
            da, db, *grads = torch.autograd.grad(loss / len(labels), (left, right, *head))
            projections.extend((left, right))
            upstream.extend((da, db))
            head_grads.append(grads)

        # 按整批反传的逆序累加各块对共享分类头的梯度。
        by_parameter = zip(*reversed(head_grads), strict=True)
        for param, contributions in zip(head, by_parameter, strict=True):
            param.grad = sum(contributions)
        torch.autograd.backward(projections, upstream)
        return total / len(labels)

    def forward(self, batch: DrugPairBatch, log_prior: Tensor, rules=RULES) -> dict[str, Tensor]:
        """训练和推理共用同一条局部分类路径，按输入行序返回药对得分。"""
        results = []
        for _, left, right, block in self.projected_blocks(batch):
            logits = self.local_logits(left, right, block)
            results.append(pool_scores(logits, block.counts, log_prior, rules))
        return {rule: torch.cat([scores[rule] for scores in results]) for rule in rules}
