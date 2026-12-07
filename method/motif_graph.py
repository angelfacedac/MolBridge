"""在药对中构造带跨分子 motif 学习边的两层图。"""

import math

import torch
from torch import Tensor, nn

from .data.motif import MotifPairBatch


class MotifJointGraph(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.head_shape = (num_heads, hidden_dim // num_heads)
        self.edge_qk = nn.Linear(hidden_dim, 2 * hidden_dim)
        bound = math.sqrt(6 / (4 * hidden_dim))
        nn.init.uniform_(self.edge_qk.weight, -bound, bound)
        nn.init.zeros_(self.edge_qk.bias)
        self.edge_dropout = nn.Dropout(dropout)

    def cross_edges(self, motifs: Tensor, valid: Tensor, left: Tensor) -> Tensor:
        """行是接收消息的 motif，列只保留另一种药的有效 motif。"""
        query, key = self.edge_qk(motifs).chunk(2, dim=-1)
        query = query.unflatten(-1, self.head_shape).transpose(1, 2)
        key = key.unflatten(-1, self.head_shape).transpose(1, 2)
        scores = (query / math.sqrt(query.size(-1))) @ key.transpose(-2, -1)
        cross = (left[:, :, None] != left[:, None, :]) & valid[:, :, None] & valid[:, None, :]
        scores = scores.masked_fill(~cross[:, None], float("-inf"))
        # 补位行先设为有限值，再把其 softmax 结果清零。
        scores = scores.masked_fill(~valid[:, None, :, None], 0)
        weights = scores.softmax(dim=-1).masked_fill(~cross[:, None], 0)
        return self.edge_dropout(weights).mean(dim=1)

    def forward(
        self, atoms: Tensor, bonds: Tensor, flat_atom: Tensor, batch: MotifPairBatch
    ) -> tuple[Tensor, Tensor, Tensor]:
        batch_size, atom_width, hidden_dim = atoms.shape
        motif_width = batch.max_motifs
        width = atom_width + motif_width
        device = atoms.device

        # 按归属对真实原子求均值，跨分子打分也从这些均值向原子编码器传梯度。
        atom_vectors = atoms.flatten(0, 1).index_select(0, flat_atom)
        motif_count = len(batch.motif_sizes)
        motif_vectors = atoms.new_zeros((motif_count, hidden_dim))
        motif_vectors.index_add_(0, batch.atom_to_motif, atom_vectors)
        motif_vectors = motif_vectors / batch.motif_sizes[:, None]

        lengths = batch.motif_ptr.diff()
        motif_pair = torch.arange(batch_size, device=device).repeat_interleave(lengths, output_size=motif_count)
        local_motif = torch.arange(motif_count, device=device) - batch.motif_ptr[motif_pair]
        flat_motif = motif_pair * motif_width + local_motif
        motifs = atoms.new_zeros((batch_size * motif_width, hidden_dim))
        motifs.index_copy_(0, flat_motif, motif_vectors)
        motifs = motifs.view(batch_size, motif_width, hidden_dim)
        positions = torch.arange(motif_width, device=device)[None, :]
        valid = positions < lengths[:, None]
        left = positions < batch.left_motifs[:, None]

        adjacency = bonds.new_zeros((batch_size, width, width))
        adjacency[:, :atom_width, :atom_width] = bonds
        motif_node = local_motif + atom_width
        row, col = batch.motif_bond_index
        adjacency[motif_pair[row], motif_node[row], motif_node[col]] = 1
        adjacency[motif_pair, motif_node, motif_node] = 1
        atom_pair, local_atom = flat_atom // atom_width, flat_atom % atom_width
        owner = motif_node[batch.atom_to_motif]
        adjacency[atom_pair, local_atom, owner] = 1
        adjacency[atom_pair, owner, local_atom] = 1
        adjacency[:, atom_width:, atom_width:] += self.cross_edges(motifs, valid, left)

        nodes = torch.cat((atoms, motifs), dim=1)
        real_indices = torch.cat((atom_pair * width + local_atom, motif_pair * width + motif_node))
        return nodes, adjacency, real_indices
