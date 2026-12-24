"""单分子的原子特征和化学键。"""

from typing import NamedTuple

import networkx as nx
import torch
from torch import Tensor


ATOM_DIM = 75


class MoleculeGraph(NamedTuple):
    """一个分子的原子特征 [N,F] 和化学键邻接矩阵 [N,N]。"""

    features: Tensor
    bonds: Tensor

    def to_edges(self) -> "MoleculeEdges":
        """提取原邻接的非零位置，保留方向、自环和键权重。"""
        row, column = self.bonds.nonzero(as_tuple=True)
        return MoleculeEdges.from_tensors(self.features, torch.stack((row, column)), self.bonds[row, column])


class MoleculeEdges(NamedTuple):
    """缓存的单分子输入，化学键坐标使用分子内的原子编号。"""

    features: Tensor
    bond_index: Tensor
    bond_weight: Tensor
    bridges: Tensor  # [桥边数, 2]，每条无向桥边只存一次。

    @classmethod
    def from_tensors(cls, features: Tensor, bond_index: Tensor, bond_weight: Tensor) -> "MoleculeEdges":
        """从原始缓存派生桥边。删桥不会破坏环，其余桥边也仍然是桥。"""
        graph = nx.Graph()
        graph.add_edges_from((i, j) for i, j in bond_index.t().tolist() if i < j)
        edges = sorted((min(i, j), max(i, j)) for i, j in nx.bridges(graph))
        bridges = bond_index.new_tensor(edges).reshape(-1, 2)
        return cls(features, bond_index, bond_weight, bridges)


def canonical_molecule(smiles: str):
    """建图和 BRICS 切分必须使用相同的原子编号。"""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("无法解析为含原子的分子")
    # 与公开代码保持相同的规范化、编号顺序，便于用旧权重核对编码。
    mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol, canonical=True))
    if mol is None:
        raise ValueError("规范化后的分子无法解析")
    return Chem.RenumberAtoms(mol, list(Chem.CanonicalRankAtoms(mol)))


def bond_adjacency(mol) -> Tensor:
    """生成带自环的化学键邻接矩阵。"""
    from rdkit import Chem

    bonds = torch.tensor(Chem.GetAdjacencyMatrix(mol), dtype=torch.float32)
    bonds.fill_diagonal_(1)
    return bonds


def molecule_graph(smiles: str) -> MoleculeGraph:
    """生成全部原子的特征和带自环的化学键图。"""
    from .features import atom_features

    mol = canonical_molecule(smiles)
    features = torch.tensor([atom_features(atom) for atom in mol.GetAtoms()], dtype=torch.float32)
    return MoleculeGraph(features, bond_adjacency(mol))
