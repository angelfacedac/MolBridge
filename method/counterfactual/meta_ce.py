"""Deng 的 CUDA 加速路径。直接归约两个外积引起的交叉熵变化，不展开 [试切,Meta,65]。"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _changes(prob, targets, r, s, a, b, out, size: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0)
    j = tl.program_id(1) * block + tl.arange(0, block)
    valid = j < size
    u = tl.load(r + i * size + j, mask=valid, other=0.)
    v = tl.load(s + i * size + j, mask=valid, other=0.)
    k = tl.arange(0, 64)
    left = tl.load(a + i * 65 + k)
    right = tl.load(b + i * 65 + k)
    p = tl.load(prob + j[:, None] * 65 + k[None, :], mask=valid[:, None], other=0.)
    delta = u[:, None] * left[None, :] + v[:, None] * right[None, :]
    change = tl.sum(p * libdevice.expm1(delta), 1)
    # 65 个类别中的最后一类单独累加。
    last = u * tl.load(a + i * 65 + 64) + v * tl.load(b + i * 65 + 64)
    change += tl.load(prob + j * 65 + 64, mask=valid, other=0.) * libdevice.expm1(last)
    y = tl.load(targets + j, mask=valid, other=0)
    truth = u * tl.load(a + i * 65 + y) + v * tl.load(b + i * 65 + y)
    total = tl.sum(libdevice.log1p(change) - truth, 0)
    tl.store(out + i * tl.cdiv(size, block) + tl.program_id(1), total.to(tl.float64))


def cuda_changes(prob, targets, r, s, a, b):
    size, block = len(targets), 16
    partial = torch.empty((len(r), triton.cdiv(size, block)), dtype=torch.float64, device=r.device)
    with torch.cuda.device(r.device):
        _changes[partial.shape](prob.contiguous(), targets.contiguous(), r.contiguous(), s.contiguous(),
                                a.contiguous(), b.contiguous(), partial, size, block)
    return partial.sum(1) / size
