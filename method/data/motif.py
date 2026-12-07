"""BRICS 切分的静态结果与药对组批。"""

from itertools import accumulate
from typing import NamedTuple, Sequence

import torch
from torch import Tensor

from .molecule import MoleculeEdges, atom_graph, canonical_molecule
from .pair import DrugPairBatch


class MoleculeMotifs(NamedTuple):
    atoms: MoleculeEdges
    atom_to_motif: Tensor
    motif_sizes: Tensor
    motif_bond_index: Tensor


def molecule_motifs(smiles: str) -> MoleculeMotifs:
    """在原子编号一致的分子上切分，原子层仍保留全部化学键。"""
    from rdkit import Chem
    from rdkit.Chem import BRICS

    mol = canonical_molecule(smiles)
    cuts = [endpoints for endpoints, _ in BRICS.FindBRICSBonds(mol)]
    cut_bonds = [mol.GetBondBetweenAtoms(*endpoints).GetIdx() for endpoints in cuts]
    # 不添加虚拟原子，片段成员可直接使用原分子的原子编号。
    cut_mol = Chem.FragmentOnBonds(mol, cut_bonds, addDummies=False) if cuts else mol
    fragments = Chem.GetMolFrags(cut_mol)
    assignment = [0] * mol.GetNumAtoms()
    for motif, fragment in enumerate(fragments):
        for atom in fragment:
            assignment[atom] = motif

    motif_edges = set()
    for left, right in cuts:
        a, b = assignment[left], assignment[right]
        if a != b:
            motif_edges.update(((a, b), (b, a)))
    bond_index = torch.tensor(sorted(motif_edges), dtype=torch.long).reshape(-1, 2).T.contiguous()
    return MoleculeMotifs(
        atom_graph(mol).to_edges(), torch.tensor(assignment), torch.tensor([len(fragment) for fragment in fragments]),
        bond_index,
    )


class MotifPairBatch(NamedTuple):
    """原子保持原有批次布局，motif 也按左 0、右 0、左 1、右 1 紧凑排列。"""

    atoms: DrugPairBatch
    atom_to_motif: Tensor
    motif_sizes: Tensor
    motif_bond_index: Tensor
    motif_ptr: Tensor
    left_motifs: Tensor
    max_motifs: int

    @classmethod
    def from_pairs(cls, pairs: Sequence[tuple[MoleculeMotifs, MoleculeMotifs]]) -> "MotifPairBatch":
        atoms = DrugPairBatch.from_pairs([(left.atoms, right.atoms) for left, right in pairs])
        molecules = [mol for pair in pairs for mol in pair]
        counts = [len(mol.motif_sizes) for mol in molecules]
        starts = list(accumulate(counts, initial=0))
        assignment = torch.cat([mol.atom_to_motif + start for mol, start in zip(molecules, starts[:-1])])
        bonds = torch.cat([mol.motif_bond_index + start for mol, start in zip(molecules, starts[:-1])], dim=1)
        motif_sizes = torch.cat([mol.motif_sizes for mol in molecules])
        max_motifs = max(left + right for left, right in zip(counts[::2], counts[1::2]))
        return cls(atoms, assignment, motif_sizes, bonds, torch.tensor(starts[::2]),
                   torch.tensor(counts[::2]), max_motifs)

    def to(self, device: torch.device) -> "MotifPairBatch":
        return MotifPairBatch(
            self.atoms.to(device), self.atom_to_motif.to(device), self.motif_sizes.to(device),
            self.motif_bond_index.to(device), self.motif_ptr.to(device), self.left_motifs.to(device),
            self.max_motifs,
        )
