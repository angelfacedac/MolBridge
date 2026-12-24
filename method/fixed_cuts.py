"""OPT-004/10 第三阶段：按原始行序缓存切法，训练时只打乱已经切好的药对。"""

from functools import lru_cache

import torch
from torch.utils.data import DataLoader

from .data import collate_pairs
from .model import assemble_pair


@torch.no_grad()
def greedy_masks(policy, loader, device):
    """每行按左、右两侧的桥边顺序记录删除位置，补位始终为 False。"""
    policy.eval()
    masks = []
    for batch, _ in loader:
        pairs = batch.to(device)
        path = policy(pairs, assemble_pair(pairs), sample=False)
        masks.extend(path.removed.cpu().unbind())
    return torch.nn.utils.rnn.pad_sequence(masks, batch_first=True)


def fixed_loader(records, cache, settings, masks, *, shuffle=False):
    """只复制切分涉及的键权重。相同药物在不同药对中可以有不同的切法。"""
    @lru_cache(maxsize=None)
    def cut(smiles, indices):
        graph = cache[smiles]
        if not indices:
            return graph
        weights = graph.bond_weight.clone()
        row, col = graph.bond_index
        for k in indices:
            i, j = graph.bridges[k]
            weights[((row == i) & (col == j)) | ((row == j) & (col == i))] = 0
        return graph._replace(bond_weight=weights)

    samples = []
    for (a, b, label), mask in zip(records, masks, strict=True):
        split = len(cache[a].bridges)
        left = tuple(mask[:split].nonzero().flatten().tolist())
        right = tuple(mask[split:].nonzero().flatten().tolist())
        samples.append((cut(a, left), cut(b, right), label))
    return DataLoader(samples, batch_size=settings["batch_size"], shuffle=shuffle,
                      num_workers=settings["num_workers"], collate_fn=collate_pairs)
