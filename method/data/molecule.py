"""单分子的原子特征和化学键。"""

from typing import NamedTuple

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
        return MoleculeEdges(self.features, torch.stack((row, column)), self.bonds[row, column])


class MoleculeEdges(NamedTuple):
    """缓存的单分子输入，化学键坐标使用分子内的原子编号。"""

    features: Tensor
    bond_index: Tensor
    bond_weight: Tensor


def canonical_molecule(smiles: str):
    """生成原子编号与 C24 一致的 RDKit 分子。"""
    # 只有从 SMILES 构图时才需要化学工具，模型可以直接接收已有的张量。
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("无法解析为含原子的分子")
    # 与公开代码保持相同的规范化、编号顺序，便于用旧权重核对编码。
    mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol, canonical=True))
    if mol is None:
        raise ValueError("规范化后的分子无法解析")
    return Chem.RenumberAtoms(mol, list(Chem.CanonicalRankAtoms(mol)))


def atom_graph(mol) -> MoleculeGraph:
    """生成全部原子的特征和带自环的化学键图。"""
    from rdkit import Chem
    from .features import atom_features

    features = torch.tensor([atom_features(atom) for atom in mol.GetAtoms()], dtype=torch.float32)
    bonds = torch.tensor(Chem.GetAdjacencyMatrix(mol), dtype=torch.float32)
    bonds.fill_diagonal_(1)
    return MoleculeGraph(features, bonds)


def molecule_graph(smiles: str) -> MoleculeGraph:
    return atom_graph(canonical_molecule(smiles))
