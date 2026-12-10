"""MolBridge 的 motif 三专家传播与多尺度原子读出。"""

import torch
from torch import Tensor, nn

from .data.molecule import ATOM_DIM
from .data.motif import MotifPairBatch
from .data.pair import DrugPairBatch
from .expert_routing import MotifExpertRouting
from .motif_graph import assemble_motif_graph


def assemble_pair(pairs: DrugPairBatch) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """从紧凑药对批次生成稠密特征、化学键图、补位掩码和真实原子索引。"""
    lengths = pairs.pair_ptr.diff()
    batch_size, width = len(lengths), pairs.max_atoms
    atom_count, atom_dim = pairs.features.shape
    device = pairs.features.device

    # 从连续原子编号算出所属药对及在该药对中的位置。
    pair_index = torch.arange(batch_size, device=device).repeat_interleave(lengths, output_size=atom_count)
    local_atom = torch.arange(atom_count, device=device) - pairs.pair_ptr[pair_index]
    flat_atom = pair_index * width + local_atom
    features = pairs.features.new_zeros((batch_size * width, atom_dim))
    features.index_copy_(0, flat_atom, pairs.features)

    row, column = pairs.bond_index
    bonds = pairs.bond_weight.new_zeros((batch_size, width, width))
    bonds[pair_index[row], local_atom[row], local_atom[column]] = pairs.bond_weight
    padding = torch.arange(width, device=device)[None, :] >= lengths[:, None]
    return features.view(batch_size, width, atom_dim), bonds, padding, flat_atom


class GraphRefinementBlock(nn.Module):
    """用聚合后的消息更新原子和 motif 表示。"""

    def __init__(self, hidden_dim: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.message_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
            nn.Dropout(dropout),
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)

    def forward(self, nodes: Tensor, messages: Tensor, real_indices: Tensor | None = None) -> Tensor:
        nodes = self.message_norm(nodes + messages)
        if real_indices is None:
            return self.ffn_norm(nodes + self.ffn(nodes))

        # LayerNorm 和 FFN 都逐节点计算，补位行可跳过，传播前再恢复批次形状。
        flat_nodes = nodes.flatten(0, 1)
        real_nodes = flat_nodes.index_select(0, real_indices)
        updated = self.ffn_norm(real_nodes + self.ffn(real_nodes))
        return updated.new_zeros(flat_nodes.shape).index_copy_(0, real_indices, updated).view_as(nodes)


class MolBridge(nn.Module):
    """预测每个药对的事件分数，输出形状为 [药对数, 类别数]。"""

    def __init__(
        self,
        num_classes: int,
        atom_dim: int = ATOM_DIM,
        hidden_dim: int = 256,
        ffn_dim: int = 2048,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
        classifier_dim: int = 256,
    ):
        super().__init__()
        if num_classes < 1 or num_layers < 1:
            raise ValueError("类别数和图细化层数必须大于零")
        if hidden_dim < 1 or num_heads < 1 or hidden_dim % num_heads != 0:
            raise ValueError("隐藏维度和头数须为正整数，且隐藏维度须能被头数整除")
        self.atom_encoder = nn.Sequential(
            nn.Linear(atom_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList(
            GraphRefinementBlock(hidden_dim, ffn_dim, dropout) for _ in range(num_layers)
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, classifier_dim),
            nn.ReLU(),
            nn.LayerNorm(classifier_dim),
            nn.Dropout(dropout),
            nn.Linear(classifier_dim, num_classes),
        )
        self.expert_routing = MotifExpertRouting(hidden_dim, num_heads, dropout)

    def forward(self, batch: MotifPairBatch) -> Tensor:
        """同步更新原子和 motif，最后从真实原子读出药对分数。"""
        atom_features, bonds, padding_mask, flat_atom = assemble_pair(batch.atoms)
        atoms = self.atom_encoder(atom_features)
        graph = assemble_motif_graph(batch)
        batch_size, atom_width, hidden_dim = atoms.shape
        motif_width = batch.max_motifs
        motifs = atoms.new_zeros((batch_size, motif_width, hidden_dim))

        # MGRM 在每个药对中先排列原子，再排列 motif。
        joint_width = atom_width + motif_width
        atom_indices = (flat_atom // atom_width) * joint_width + flat_atom % atom_width
        motif_indices = (graph.flat_motif // motif_width) * joint_width + graph.flat_motif % motif_width + atom_width
        real_indices = torch.cat((atom_indices, motif_indices))

        multiscale = atoms
        for block in self.blocks:
            # 原子沿化学键收消息，也直接接收其所属 motif 的当前状态。
            atom_messages = bonds @ atoms
            owner_states = motifs.flatten(0, 1).index_select(0, graph.atom_owner)
            atom_messages = atom_messages.flatten(0, 1).index_add(0, flat_atom, owner_states).view_as(atoms)
            motif_messages = self.expert_routing(atoms, motifs, graph, flat_atom)

            nodes = torch.cat((atoms, motifs), dim=1)
            messages = torch.cat((atom_messages, motif_messages), dim=1)
            atoms, motifs = block(nodes, messages, real_indices).split((atom_width, motif_width), dim=1)
            multiscale = multiscale + atoms
        pair_features = multiscale.masked_fill(padding_mask.unsqueeze(-1), 0).sum(dim=1)
        return self.classifier(pair_features)
