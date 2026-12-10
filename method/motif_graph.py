"""为 motif 传播整理分子内邻接和原子归属索引。"""

from typing import NamedTuple

import torch
from torch import Tensor

from .data.motif import MotifPairBatch


class MotifGraph(NamedTuple):
    intra_bonds: Tensor
    valid: Tensor
    left: Tensor
    flat_motif: Tensor
    atom_owner: Tensor


def assemble_motif_graph(batch: MotifPairBatch) -> MotifGraph:
    lengths = batch.motif_ptr.diff()
    batch_size, motif_width = len(lengths), batch.max_motifs
    device = batch.motif_ptr.device

    motif_count = len(batch.motif_sizes)
    pair_index = torch.arange(batch_size, device=device).repeat_interleave(lengths, output_size=motif_count)
    local_motif = torch.arange(motif_count, device=device) - batch.motif_ptr[pair_index]
    flat_motif = pair_index * motif_width + local_motif

    intra_bonds = batch.atoms.bond_weight.new_zeros((batch_size, motif_width, motif_width))
    row, col = batch.motif_bond_index
    intra_bonds[pair_index[row], local_motif[row], local_motif[col]] = 1
    intra_bonds[pair_index, local_motif, local_motif] = 1

    positions = torch.arange(motif_width, device=device)[None, :]
    valid = positions < lengths[:, None]
    left = positions < batch.left_motifs[:, None]
    # 与紧凑原子顺序对齐，指向所属 motif 在补齐批次中的扁平位置。
    atom_owner = flat_motif[batch.atom_to_motif]
    return MotifGraph(intra_bonds, valid, left, flat_motif, atom_owner)
