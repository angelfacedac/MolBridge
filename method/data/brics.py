"""OPT-004/11 按分子切断全部 BRICS 候选键，保留原始原子编码。"""

from .molecule import MoleculeGraph, bond_adjacency, canonical_molecule


def brics_edges(mol):
    """在完整分子上固定无向候选键及其顺序，供 /11 和 /15 共用。"""
    from rdkit.Chem import BRICS

    return sorted({tuple(sorted(edge)) for edge, _ in BRICS.FindBRICSBonds(mol)})


def brics_graphs(cache):
    """每种 SMILES 只切一次。返回本次使用的图和切口记录，磁盘缓存始终保存完整图。"""
    from rdkit import Chem

    graphs, details = {}, {}
    for smiles, graph in cache.items():
        mol = Chem.RWMol(canonical_molecule(smiles))
        # 先在完整图上找齐所有切口，再移除无向键。原子编号不变，也不添加虚拟原子。
        cuts = brics_edges(mol)
        for i, j in cuts:
            mol.RemoveBond(i, j)
        if cuts:
            graph = MoleculeGraph(graph.features, bond_adjacency(mol)).to_edges()
        graphs[smiles] = graph
        sizes = sorted(map(len, Chem.GetMolFrags(mol)), reverse=True)
        details[smiles] = {"smiles": smiles, "cuts": cuts, "component_sizes": sizes}
    return graphs, details
