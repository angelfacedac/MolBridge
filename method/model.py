"""仅使用药物 ID 的模型与 MolBridge 图模型。"""

import math

import torch
from torch import Tensor, nn

from .data.molecule import ATOM_DIM
from .data.pair import DrugPairBatch


def make_classifier(hidden_dim: int, classifier_dim: int, dropout: float, num_classes: int) -> nn.Sequential:
    """两种模型沿用相同的药对分类头。"""
    return nn.Sequential(
        nn.Linear(hidden_dim, classifier_dim),
        nn.ReLU(),
        nn.LayerNorm(classifier_dim),
        nn.Dropout(dropout),
        nn.Linear(classifier_dim, num_classes),
    )


class AdditiveDrugScores(nn.Module):
    """INV-003/OPT-003/2。每种药学习一行事件得分，药对的得分逐类相加。"""

    def __init__(self, num_drugs: int, num_classes: int):
        super().__init__()
        if min(num_drugs, num_classes) < 1:
            raise ValueError("药物数和类别数必须为正数")
        # 两侧共享同一张全零初始化的表。编号 0 对应未见药物，始终贡献 0。
        self.scores = nn.Embedding(num_drugs + 1, num_classes, padding_idx=0)
        nn.init.zeros_(self.scores.weight)

    def forward(self, pairs: Tensor) -> Tensor:
        if pairs.ndim != 2 or pairs.size(1) != 2:
            raise ValueError("每个药对需要两个药物 ID")
        # 交叉熵直接接收原始得分，评估时再对事件维做 Softmax。
        return self.scores(pairs).sum(dim=1)


class DrugIDModel(nn.Module):
    """INV-003/OPT-001/1。输入为形状 [药对数, 2] 的药物 ID。"""

    def __init__(self, num_drugs: int, num_classes: int, hidden_dim: int = 256,
                 classifier_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        if min(num_drugs, num_classes, hidden_dim, classifier_dim) < 1:
            raise ValueError("药物数、类别数和隐藏维度必须为正数")
        # 第 0 行初始化为全零，反向传播时不更新。
        self.drug_embedding = nn.Embedding(num_drugs + 1, hidden_dim, padding_idx=0)
        self.classifier = make_classifier(hidden_dim, classifier_dim, dropout, num_classes)

    def forward(self, pairs: Tensor) -> Tensor:
        if pairs.ndim != 2 or pairs.size(1) != 2:
            raise ValueError("每个药对需要两个药物 ID")
        drug_vectors = self.drug_embedding(pairs)
        return self.classifier(drug_vectors.sum(dim=1))


def assemble_pair(pairs: DrugPairBatch) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """从紧凑批次直接生成 C24 的稠密输入，并返回真实原子的扁平索引。"""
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
    """在同一张联合图上传递消息，再用前馈网络更新每个原子。"""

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

    def forward(self, atoms: Tensor, adjacency: Tensor, real_indices: Tensor | None = None) -> Tensor:
        messages = adjacency @ atoms
        atoms = self.message_norm(atoms + messages)
        if real_indices is None:
            return self.ffn_norm(atoms + self.ffn(atoms))

        # LayerNorm 和 FFN 都逐原子计算，补位行可跳过，传播前再恢复批次形状。
        flat_atoms = atoms.flatten(0, 1)
        real_atoms = flat_atoms.index_select(0, real_indices)
        updated = self.ffn_norm(real_atoms + self.ffn(real_atoms))
        return updated.new_zeros(flat_atoms.shape).index_copy_(0, real_indices, updated).view_as(atoms)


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
        use_learned_graph: bool = True,
    ):
        super().__init__()
        if num_classes < 1 or num_layers < 1:
            raise ValueError("类别数和图细化层数必须大于零")
        if hidden_dim < 1 or num_heads < 1 or hidden_dim % num_heads != 0:
            raise ValueError("隐藏维度和头数须为正整数，且隐藏维度须能被头数整除")
        self.use_learned_graph = use_learned_graph
        self.atom_encoder = nn.Sequential(
            nn.Linear(atom_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        # 两种设置都沿用 C24 的初始化顺序，使后续共享层在相同种子下初值一致。
        edge_qk = nn.Linear(hidden_dim, 2 * hidden_dim)
        # 原注意力对合并的 Q/K/V 权重做 Xavier 初始化，保留其中 Q、K 的取值范围。
        bound = math.sqrt(6 / (hidden_dim + 3 * hidden_dim))
        nn.init.uniform_(edge_qk.weight, -bound, bound)
        nn.init.zeros_(edge_qk.bias)
        if self.use_learned_graph:
            self.head_shape = (num_heads, hidden_dim // num_heads)
            self.edge_qk = edge_qk
            self.edge_dropout = nn.Dropout(dropout)
            # 各层共享同一张图，混合比例只用一个标量。
            self.graph_mix_logit = nn.Parameter(torch.tensor(0.0))
        self.blocks = nn.ModuleList(
            GraphRefinementBlock(hidden_dim, ffn_dim, dropout) for _ in range(num_layers)
        )
        self.classifier = make_classifier(hidden_dim, classifier_dim, dropout, num_classes)

    def joint_adjacency(self, atoms: Tensor, bonds: Tensor, padding_mask: Tensor) -> Tensor:
        """构造供所有图细化层共用的邻接矩阵。"""
        if not self.use_learned_graph:
            return bonds

        # 在药对的全部有效原子上学习连边，再与含自环的化学键图混合。
        # 保留原建图方式：打分器独立学习，原子编码器的梯度来自后续消息传递。
        query, key = self.edge_qk(atoms.detach()).chunk(2, dim=-1)
        # 每个头独立比较原子，形状为 [药对数, 头数, 原子数, 每头维度]。
        query = query.unflatten(-1, self.head_shape).transpose(1, 2)
        key = key.unflatten(-1, self.head_shape).transpose(1, 2)
        scores = (query / math.sqrt(query.size(-1))) @ key.transpose(-2, -1)
        scores = scores.masked_fill(padding_mask[:, None, None, :], float("-inf"))
        # 对有效目标原子归一化，每个头单独做 dropout，再平均得到一张学习图。
        per_head_weights = scores.softmax(dim=-1)
        # 补位源原子的整行在 softmax 后清零，避免全 -inf 行产生 NaN。
        per_head_weights = per_head_weights.masked_fill(padding_mask[:, None, :, None], 0)
        per_head_weights = self.edge_dropout(per_head_weights)
        edge_weights = per_head_weights.mean(dim=1)

        mix = self.graph_mix_logit.sigmoid()
        adjacency = (1 - mix) * bonds + mix * edge_weights
        padded_edges = padding_mask.unsqueeze(1) | padding_mask.unsqueeze(2)
        return adjacency.masked_fill(padded_edges, 0)

    def forward(self, batch: DrugPairBatch) -> Tensor:
        """对一批药对建图、传播并分类，返回每个药对的类别分数。"""
        atom_features, bonds, padding_mask, flat_atom = assemble_pair(batch)
        atoms = self.atom_encoder(atom_features)
        adjacency = self.joint_adjacency(atoms, bonds, padding_mask)

        # FFN 复用拼图时算出的真实原子索引。
        real_indices = flat_atom if len(flat_atom) < padding_mask.numel() else None

        # 读出同时使用初始特征与每一层的输出，保留不同传播深度的信息。
        multiscale = atoms
        for block in self.blocks:
            atoms = block(atoms, adjacency, real_indices)
            multiscale = multiscale + atoms
        pair_features = multiscale.masked_fill(padding_mask.unsqueeze(-1), 0).sum(dim=1)
        return self.classifier(pair_features)
