"""在原图上确定 BRICS 候选键。/11 全切，/16 按全局规则恢复原有键。"""

from .molecule import MoleculeGraph, bond_adjacency, canonical_molecule


def brics_rules(mol):
    """按原子编号排序，每条无向键对应一个与端点顺序无关的规则。"""
    from rdkit.Chem import BRICS

    rules = {}
    for (i, j), (a, b) in BRICS.FindBRICSBonds(mol):
        bond = str(mol.GetBondBetweenAtoms(i, j).GetBondType())
        rules[min(i, j), max(i, j)] = (*sorted((int(a), int(b))), bond)
    return dict(sorted(rules.items()))


def brics_edges(mol):
    return list(brics_rules(mol))


def brics_graphs(cache, restored=()):
    """每种 SMILES 只切一次。返回本次使用的图和切口记录，磁盘缓存始终保存完整图。"""
    from rdkit import Chem

    restored = set(restored)
    graphs, details = {}, {}
    for smiles, graph in cache.items():
        mol = Chem.RWMol(canonical_molecule(smiles))
        # 先在完整图上找齐所有切口，再移除无向键。原子编号不变，也不添加虚拟原子。
        cuts = [edge for edge, rule in brics_rules(mol).items() if rule not in restored]
        for i, j in cuts:
            mol.RemoveBond(i, j)
        if cuts:
            graph = MoleculeGraph(graph.features, bond_adjacency(mol)).to_edges()
        graphs[smiles] = graph
        sizes = sorted(map(len, Chem.GetMolFrags(mol)), reverse=True)
        details[smiles] = {"smiles": smiles, "cuts": cuts, "component_sizes": sizes}
    return graphs, details
