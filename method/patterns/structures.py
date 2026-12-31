"""AN-003 的有序配对使用 BRICS 可生成的结构，不在原图上放宽匹配。"""

import json
import re

import numpy as np
from rdkit import Chem
from rdkit.Chem import BRICS, rdFingerprintGenerator


FP_SIZE = 2048
RADIUS = 3
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=RADIUS, fpSize=FP_SIZE)


def _connected_atoms(mol):
    """在片段图上从单片段向外扩展，枚举每个连通组合一次。"""
    cuts = [edge for edge, _ in BRICS.FindBRICSBonds(mol)]
    broken = Chem.RWMol(mol)
    for i, j in cuts:
        broken.RemoveBond(i, j)
    parts = Chem.GetMolFrags(broken)
    owner = {atom: i for i, part in enumerate(parts) for atom in part}
    neighbors = [set() for _ in parts]
    for i, j in cuts:
        a, b = owner[i], owner[j]
        neighbors[a].add(b)
        neighbors[b].add(a)

    todo = [frozenset([i]) for i in range(len(parts))]
    seen = set(todo)
    while todo:
        group = todo.pop()
        yield sorted(atom for i in group for atom in parts[i])
        for j in set.union(*(neighbors[i] for i in group)) - group:
            extended = group | {j}
            if extended not in seen:
                seen.add(extended)
                todo.append(extended)


def _atom_key(atom):
    # 临时用同位素编号编码元素、芳香性、形式电荷，避免母体价态参与规范化。
    charge = atom.GetFormalCharge()
    if not -4 <= charge <= 5:
        raise ValueError(f"超出 AN-003 原子编码范围的形式电荷 {charge}")
    key = Chem.Atom(0)
    key.SetNoImplicit(True)
    key.SetIsotope(100 * atom.GetAtomicNum() + 10 * atom.GetIsAromatic() + charge + 4)
    return key


def _token(match):
    number, state = divmod(int(match[1]), 100)
    aromatic, charge = divmod(state, 10)
    symbol = Chem.GetPeriodicTable().GetElementSymbol(number)
    if aromatic:
        symbol = symbol.lower()
    if number == 1:
        symbol = "#1;A;"
    return f"[{symbol}{charge - 4:+d}]"


def _canonical_molecule(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError(f"无效的 SMILES {smiles!r}")
    canonical = Chem.MolToSmiles(mol)
    order = json.loads(mol.GetProp("_smilesAtomOutputOrder"))
    mol = Chem.MolFromSmiles(canonical)
    permutation = list(Chem.CanonicalRankAtoms(mol))
    return Chem.RenumberAtoms(mol, permutation), [order[i] for i in permutation]


def _occurrences(mol):
    atoms = [_atom_key(a) for a in mol.GetAtoms()]
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondType()) for b in mol.GetBonds()]
    for selected in _connected_atoms(mol):
        graph = Chem.RWMol()
        indices = {i: graph.AddAtom(atoms[i]) for i in selected}
        for i, j, kind in bonds:
            if i in indices and j in indices:
                graph.AddBond(indices[i], indices[j], kind)
        code = Chem.MolToSmiles(graph, allBondsExplicit=True)
        yield re.sub(r"\[(\d+)\*\]", _token, code), selected


def substructures(smiles):
    """返回该药物的规范 SMARTS 集合。相同结构在同一药物中只记一次。"""
    mol, _ = _canonical_molecule(smiles)
    return {key for key, _ in _occurrences(mol)}


def atom_features(smiles):
    """保留同一模式的全部位置和完整分子的逐中心 ECFP，按输入 SMILES 的 RDKit 原子编号。"""
    mol, order = _canonical_molecule(smiles)
    positions = {}
    for key, selected in _occurrences(mol):
        positions.setdefault(key, set()).update(order[i] for i in selected)
    info = rdFingerprintGenerator.AdditionalOutput()
    info.AllocateBitInfoMap()
    _MORGAN.GetCountFingerprint(Chem.MolFromSmiles(smiles), additionalOutput=info)
    centers = np.zeros((len(order), FP_SIZE), dtype=np.float32)
    for bit, hits in info.GetBitInfoMap().items():
        for atom, _ in hits:
            centers[atom, bit] += 1
    return positions, centers


def fingerprint(key):
    """对 AN-003 的规范键计算 ECFP6 计数，仅保留子图的原子和内部键。"""
    # 这些 SMARTS 只有一种非 SMILES 记号（显式氢）。保留原芳香性，
    # 不补氢或引入断键标记，也不对局部芳香环重新分配键型。
    fragment = Chem.MolFromSmiles(key.replace("#1;A;", "H"), sanitize=False)
    if fragment is None:
        raise ValueError(f"无效的 AN-003 子结构 {key!r}")
    fragment.UpdatePropertyCache(strict=False)
    Chem.GetSymmSSSR(fragment)
    return _MORGAN.GetCountFingerprintAsNumPy(fragment)
