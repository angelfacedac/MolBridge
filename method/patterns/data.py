"""从 Deng 原训练集分别统计 Train 和 Meta 的有序模式。"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
from filelock import FileLock
from rdkit import rdBase

from ..counterfactual.experiment import meta_indices
from ..data import read_pairs
from ..stages import sha256
from .structures import FP_SIZE, RADIUS, fingerprint, substructures


CLASSES = 65


@dataclass
class PatternData:
    info: dict
    keys: np.ndarray
    fingerprints: np.ndarray
    prior: np.ndarray
    train: np.ndarray  # 每行是两个子结构的下标
    train_counts: np.ndarray
    meta: np.ndarray
    meta_counts: np.ndarray
    train_index: np.ndarray  # 每条 Meta 模式对应的 Train 库下标，-1 为未入库
    singleton: np.ndarray
    disjoint_counts: np.ndarray


@dataclass
class _Hits:
    codes: np.ndarray
    singletons: np.ndarray
    owner: np.ndarray  # 每次命中的模式下标
    rows: np.ndarray   # 每次命中对应的药对行号


def _enumerate(drug_pairs, sources, size):
    """同一药对的两侧均已去重。按 X * size + Y 排序，保留支持度至少为 2 的模式。"""
    products = [(sources[a][:, None] * size + sources[b]).ravel() for a, b in drug_pairs]
    rows = np.repeat(np.arange(len(products), dtype=np.int32), [p.size for p in products])
    codes = np.concatenate(products)
    del products
    order = np.argsort(codes, kind="stable")
    codes, rows = codes[order], rows[order]
    del order
    start = np.r_[0, np.flatnonzero(codes[1:] != codes[:-1]) + 1]
    counts = np.diff(np.r_[start, len(codes)])
    keep = counts >= 2
    if not keep.any():
        raise ValueError("该划分没有至少命中两个药对的结构配对模式")
    owner = np.repeat(np.arange(keep.sum(), dtype=np.int32), counts[keep])
    return _Hits(codes[start[keep]], codes[start[~keep]], owner, rows[np.repeat(keep, counts)])


def _histogram(hits, labels, mask=None):
    counts = np.zeros((len(hits.codes), CLASSES), dtype=np.int32)
    owner, rows = hits.owner, hits.rows
    if mask is not None:
        owner, rows = owner[mask], rows[mask]
    np.add.at(counts, (owner, labels[rows]), 1)
    return counts


def _meta_groups(train, meta, train_pairs, meta_pairs, num_drugs):
    """逐模式排除在该模式 Train 命中记录的任一侧出现过的药物。"""
    _, train_ids, meta_ids = np.intersect1d(train.codes, meta.codes, assume_unique=True, return_indices=True)
    train_index = np.full(len(meta.codes), -1, dtype=np.int64)
    train_index[meta_ids] = train_ids
    singleton = np.isin(meta.codes, train.singletons, assume_unique=True, kind="sort")

    meta_index = np.full(len(train.codes), -1, dtype=np.int32)
    meta_index[train_ids] = meta_ids
    matches = meta_index[train.owner]
    valid = matches >= 0
    seen = np.zeros((len(meta.codes), num_drugs), dtype=bool)
    seen[matches[valid, None], train_pairs[train.rows[valid]]] = True
    disjoint = (train_index[meta.owner] >= 0) & ~seen[meta.owner[:, None], meta_pairs[meta.rows]].any(1)
    return train_index, singleton, disjoint


def _stats(pairs, hits, counts, indices):
    return {
        "drug_pairs": len(pairs), "covered_pairs": len(np.unique(hits.rows)),
        "labels": int((counts.sum(0) > 0).sum()), "patterns": len(indices),
        "hits": len(hits.rows), "structures": len(np.unique(indices)),
        "candidates": len(hits.codes) + len(hits.singletons),
    }


def build_data(train_records, meta_records, source):
    """只有无监督的子结构字典共用，支持度、命中标签在两个划分内独立统计。"""
    smiles = sorted({s for records in (train_records, meta_records) for row in records for s in row[:2]})
    drugs = {s: i for i, s in enumerate(smiles)}
    candidates = [substructures(s) for s in smiles]
    keys = sorted(set.union(*candidates))
    ids = {key: i for i, key in enumerate(keys)}
    size = len(keys)
    dtype = np.uint32 if size < 2**16 else np.int64
    sources = [np.array(sorted(ids[k] for k in group), dtype=dtype) for group in candidates]

    def collect(records):
        pairs = np.array([(drugs[r.smile_1], drugs[r.smile_2]) for r in records], dtype=np.int32)
        labels = np.array([r.label for r in records])
        hits = _enumerate(pairs, sources, size)
        indices = np.column_stack(divmod(hits.codes, size)).astype(np.int64)
        return pairs, labels, hits, indices, _histogram(hits, labels)

    train_pairs, y, train, x, counts = collect(train_records)
    meta_pairs, meta_y, meta, mx, meta_counts = collect(meta_records)
    lookup, singleton, disjoint = _meta_groups(train, meta, train_pairs, meta_pairs, len(drugs))
    info = dict(source=source, train=_stats(train_pairs, train, counts, x),
                meta=_stats(meta_pairs, meta, meta_counts, mx))
    prior = np.bincount(y, minlength=CLASSES) / len(y)
    # 只缓存实际用到的子结构，训练和评估按批取两行，避免展开 97 万 × 4096。
    used = np.union1d(x, mx)
    keys = [keys[i] for i in used]
    fps = np.empty((len(keys), FP_SIZE), dtype=np.float32)
    for i, key in enumerate(keys):
        fps[i] = fingerprint(key)
    return PatternData(info, np.asarray(keys), fps, prior, np.searchsorted(used, x), counts,
                       np.searchsorted(used, mx), meta_counts, lookup, singleton,
                       _histogram(meta, meta_y, disjoint))


def reward_split(data_root):
    """复用 /15 的确定性划分，奖励模型和选择策略共用来源校验。"""
    path = Path(data_root) / "Deng" / "0" / "train.csv"
    records = read_pairs(path, CLASSES)
    train, meta = meta_indices(records, CLASSES)
    source = {
        "schema": 1, "rdkit": rdBase.rdkitVersion, "fp_size": FP_SIZE, "radius": RADIUS,
        "train_csv_sha256": sha256(path),
        "train_indices_sha256": hashlib.sha256(train.astype("<i8").tobytes()).hexdigest(),
        "meta_indices_sha256": hashlib.sha256(meta.astype("<i8").tobytes()).hexdigest(),
    }
    return records, train, meta, source


def load_data(data_root):
    records, train, meta, source = reward_split(data_root)
    cache = Path(data_root) / "Deng" / "0" / "pattern_reward.npz"
    with FileLock(str(cache) + ".lock"):
        try:
            with np.load(cache, allow_pickle=False) as arrays:
                info = json.loads(str(arrays["info"]))
                if info["source"] == source:
                    return PatternData(info, **{k: arrays[k] for k in arrays.files if k != "info"})
        except (FileNotFoundError, BadZipFile, EOFError, KeyError, ValueError):
            pass  # 缺失或损坏的缓存可以从 train.csv 重建。
        data = build_data([records[i] for i in train], [records[i] for i in meta], source)
        with NamedTemporaryFile(dir=cache.parent, delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, **dict(vars(data), info=json.dumps(data.info)))
            temporary.replace(cache)
        finally:
            temporary.unlink(missing_ok=True)
        return data
