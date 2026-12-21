"""INV-004/OPT-003/1：以有序原子对为节点，沿两侧化学键构建笛卡尔积图。"""

import torch
from torch import Tensor, nn

from .data import ATOM_DIM, DrugPairBatch
from .model import GraphRefinementBlock, make_classifier, make_encoder


def _expand(counts: Tensor) -> tuple[Tensor, Tensor]:
    """按段展开，返回每项所属的段号和段内位置。如 [2, 1] → [0, 0, 1], [0, 1, 0]。"""
    group = torch.arange(len(counts), device=counts.device).repeat_interleave(counts)
    starts = counts.cumsum(0) - counts
    position = torch.arange(len(group), device=counts.device) - starts[group]
    return group, position


def cartesian_graph(batch: DrugPairBatch) -> tuple[Tensor, Tensor, Tensor]:
    """把不同药对的积图紧凑放在一起，返回节点特征、稀疏邻接和每个药对的节点数。"""
    start = batch.pair_ptr[:-1]
    left_size = batch.split - start
    right_size = batch.pair_ptr[1:] - batch.split
    sizes = left_size * right_size
    offsets = sizes.cumsum(0) - sizes

    # 每张图内按行编号，(i, j) 对应 i * 右侧原子数 + j。
    pair, local = _expand(sizes)
    width = right_size[pair]
    i = start[pair] + local // width
    j = batch.split[pair] + local % width
    features = torch.cat((batch.features[i], batch.features[j]), dim=1)

    # A 的一条键在每一列复制一次，B 的一条键在每一行复制一次。
    # 两侧缓存中的自环都跳过，最后给每个配对节点统一加一个自环。
    row, col = batch.bond_index
    owner = torch.bucketize(row, batch.pair_ptr[1:], right=True)
    on_left = row < batch.split[owner]
    n, m = left_size[owner], right_size[owner]
    copies = torch.where(on_left, m, n).masked_fill(row == col, 0)
    bond, partner = _expand(copies)

    # 对左侧键 (i, k)，端点为 (i, j) 和 (k, j)，右侧键同理，固定 i。
    base = torch.where(on_left, start[owner], batch.split[owner])
    endpoints = batch.bond_index[:, bond] - base[bond]
    width = m[bond]
    edges = torch.where(on_left[bond], endpoints * width + partner, partner * width + endpoints)
    edges = edges + offsets[owner[bond]]

    count = len(features)
    diagonal = torch.arange(count, device=features.device).expand(2, -1)
    indices = torch.cat((edges, diagonal), dim=1)
    values = torch.cat((batch.bond_weight[bond], features.new_ones(count)))
    adjacency = torch.sparse_coo_tensor(indices, values, (count, count)).coalesce()
    return features, adjacency, sizes


class CartesianMolBridge(nn.Module):
    """一个药对一张积图，在配对节点上完成编码、三轮传播和多尺度求和。"""

    def __init__(
        self,
        num_classes: int,
        atom_dim: int = ATOM_DIM,
        hidden_dim: int = 256,
        ffn_dim: int = 2048,
        num_layers: int = 3,
        dropout: float = 0.1,
        classifier_dim: int = 256,
    ):
        super().__init__()
        if min(num_classes, atom_dim, hidden_dim, ffn_dim, num_layers, classifier_dim) < 1:
            raise ValueError("类别数、特征维度和传播轮数必须为正数")
        self.pair_encoder = make_encoder(2 * atom_dim, hidden_dim, dropout)
        self.blocks = nn.ModuleList(
            GraphRefinementBlock(hidden_dim, ffn_dim, dropout) for _ in range(num_layers)
        )
        self.classifier = make_classifier(hidden_dim, classifier_dim, num_classes, dropout)

    def forward(self, batch: DrugPairBatch) -> Tensor:
        features, adjacency, sizes = cartesian_graph(batch)
        nodes = self.pair_encoder(features)
        multiscale = nodes
        for block in self.blocks:
            nodes = block(nodes, adjacency)
            multiscale = multiscale + nodes

        # 按各药对的真实节点数分别求和，每个药对只输出一组分类分数。
        pooled = torch.segment_reduce(multiscale, "sum", lengths=sizes)
        return self.classifier(pooled)
