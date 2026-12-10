"""逐轮计算跨药 motif 边，并为每个 motif 融合三类消息。"""

import math

import torch
from torch import Tensor, nn

from .motif_graph import MotifGraph


class MotifExpertRouting(nn.Module):
    """三位线性专家和一个路由器，供所有传播轮次共享。"""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.head_shape = (num_heads, hidden_dim // num_heads)
        self.edge_qk = nn.Linear(hidden_dim, 2 * hidden_dim)
        # 沿用 OPT-001/1 的 Q/K 初始化范围。
        bound = math.sqrt(6 / (4 * hidden_dim))
        nn.init.uniform_(self.edge_qk.weight, -bound, bound)
        nn.init.zeros_(self.edge_qk.bias)
        self.edge_dropout = nn.Dropout(dropout)
        self.intra_expert = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.atom_expert = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.cross_expert = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.router = nn.Linear(4 * hidden_dim, 3)

    def cross_edges(self, motifs: Tensor, graph: MotifGraph) -> Tensor:
        """从本轮 motif 状态计算边权，每行只接收对侧真实 motif 的消息。"""
        query, key = self.edge_qk(motifs).chunk(2, dim=-1)
        query = query.unflatten(-1, self.head_shape).transpose(1, 2)
        key = key.unflatten(-1, self.head_shape).transpose(1, 2)
        scores = (query / math.sqrt(query.size(-1))) @ key.transpose(-2, -1)
        cross = (graph.left[:, :, None] != graph.left[:, None, :])
        cross = cross & graph.valid[:, :, None] & graph.valid[:, None, :]
        scores = scores.masked_fill(~cross[:, None], float("-inf"))
        # 补位行的分数先设为有限值，归一化后再清零。
        scores = scores.masked_fill(~graph.valid[:, None, :, None], 0)
        weights = scores.softmax(dim=-1).masked_fill(~cross[:, None], 0)
        return self.edge_dropout(weights).mean(dim=1)

    def forward(self, atoms: Tensor, motifs: Tensor, graph: MotifGraph, flat_atom: Tensor) -> Tensor:
        intra_messages = graph.intra_bonds @ self.intra_expert(motifs)
        cross_messages = self.cross_edges(motifs, graph) @ self.cross_expert(motifs)

        real_atoms = atoms.flatten(0, 1).index_select(0, flat_atom)
        atom_messages = self.atom_expert(real_atoms)
        # 按归属累加，维持每条原子到 motif 的边权为 1。
        atom_sums = atom_messages.new_zeros((motifs.size(0) * motifs.size(1), motifs.size(2)))
        atom_sums.index_add_(0, graph.atom_owner, atom_messages)
        atom_sums = atom_sums.view_as(motifs)

        router_input = torch.cat((motifs, intra_messages, atom_sums, cross_messages), dim=-1)
        intra_weight, atom_weight, cross_weight = self.router(router_input).softmax(dim=-1).split(1, dim=-1)
        messages = intra_weight * intra_messages + atom_weight * atom_sums + cross_weight * cross_messages
        return messages.masked_fill(~graph.valid.unsqueeze(-1), 0)
