"""在组建数据集前准备可跨运行复用的单分子缓存。"""

import pickle
from collections.abc import Iterable
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from filelock import FileLock
from torch import Tensor

from .molecule import MoleculeEdges, molecule_graph
from .motif import MoleculeMotifs, molecule_motifs


CACHE_FILENAME = "molecule_cache.pt"
MOTIF_CACHE_FILENAME = "motif_cache.pt"
# 原子编码、原子顺序或存储格式改变时递增。
CACHE_VERSION = 1
GraphTensors = tuple[Tensor, ...]


def _load_cache(path: Path, version: tuple[int, str]) -> dict[str, GraphTensors]:
    try:
        saved = torch.load(path, map_location="cpu", weights_only=True)
    except (FileNotFoundError, EOFError, RuntimeError, pickle.UnpicklingError):
        # 缓存是可重建的派生数据。
        return {}
    if not isinstance(saved, dict) or saved.get("version") != version:
        return {}
    molecules = saved.get("molecules")
    return molecules if isinstance(molecules, dict) else {}


def _save_cache(path: Path, version: tuple[int, str], molecules: dict[str, GraphTensors]) -> None:
    with NamedTemporaryFile(dir=path.parent, prefix=f"{path.name}.", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save({"version": version, "molecules": molecules}, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_molecule_cache(
    data_root: Path, smiles: Iterable[str], *, with_motifs: bool = False
) -> dict[str, MoleculeEdges | MoleculeMotifs]:
    """读磁盘缓存，构图并写回缺失分子，再返回本次需要的单分子输入。"""
    from rdkit import __version__ as rdkit_version

    path = data_root / (MOTIF_CACHE_FILENAME if with_motifs else CACHE_FILENAME)
    requested = tuple(dict.fromkeys(smiles))
    version = (CACHE_VERSION, rdkit_version)
    # 同一数据目录里的进程在锁内完成读、补齐和写回，避免丢掉其他运行新增的分子。
    with FileLock(f"{path}.lock"):
        molecules = _load_cache(path, version)
        missing = [value for value in requested if value not in molecules]
        for value in missing:
            try:
                if with_motifs:
                    atoms, assignment, sizes, motif_bonds = molecule_motifs(value)
                    molecules[value] = (*atoms, assignment, sizes, motif_bonds)
                else:
                    molecules[value] = tuple(molecule_graph(value).to_edges())
            except (ValueError, RuntimeError) as exc:
                raise ValueError(f"无效 SMILES {value!r}：{exc}") from exc
        if missing:
            _save_cache(path, version, molecules)
    if with_motifs:
        return {value: MoleculeMotifs(MoleculeEdges(*molecules[value][:3]), *molecules[value][3:])
                for value in requested}
    return {value: MoleculeEdges(*molecules[value]) for value in requested}
