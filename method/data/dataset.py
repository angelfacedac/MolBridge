"""读取药对 CSV，从已准备的单分子缓存取图并紧凑组批。"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import NamedTuple

import torch
from torch.utils.data import DataLoader, Dataset

from .molecule import MoleculeEdges, MoleculeGraph
from .pair import DrugPairBatch


class DrugPair(NamedTuple):
    smile_1: str
    smile_2: str
    label: int


def read_pairs(
    path: str | Path, num_classes: int | None = None, *, labels: Sequence[int] | None = None,
) -> list[DrugPair]:
    """按 CSV 行序读取药对，可按指定的原始标签顺序筛选并重新编号。"""
    if num_classes is not None and num_classes < 1:
        raise ValueError("num_classes 必须大于零")
    # 单输出二分类同样接受 0 和 1 两个标签。
    label_count = 2 if num_classes == 1 else num_classes
    label_map = None
    if labels is not None:
        if (not isinstance(labels, Sequence) or len(labels) < 2
                or any(type(label) is not int or label < 0 for label in labels)
                or len(set(labels)) != len(labels)):
            raise ValueError("labels 至少需要两个互不重复的非负整数标签。")
        if num_classes is not None and num_classes != len(labels):
            raise ValueError("num_classes 必须与 labels 的长度一致。")
        label_map = {label: index for index, label in enumerate(labels)}
    records = []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"smile_1", "smile_2", "label"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} 缺少列：{', '.join(sorted(missing))}")

        for row in reader:
            location = f"{path}:{reader.line_num}"
            if None in row:
                raise ValueError(f"{location} 列数超过表头，请检查 CSV 格式")
            try:
                label = int(row["label"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{location} 标签必须是非负整数，实际为 {row['label']!r}") from exc
            if label < 0 or (label_map is None and label_count is not None and label >= label_count):
                raise ValueError(f"{location} 标签 {label} 超出有效类别范围")
            if label_map is not None:
                if label not in label_map:
                    continue
                label = label_map[label]
            first = (row["smile_1"] or "").strip()
            second = (row["smile_2"] or "").strip()
            records.append(DrugPair(first, second, label))
    if not records:
        raise ValueError(f"{path} 没有药对记录" if label_map is None else f"{path} 没有符合 labels 的药对记录")
    return records


class DrugPairDataset(Dataset):
    """按记录顺序取出缓存的两侧分子及对应标签。"""

    def __init__(self, records: Sequence[DrugPair], molecule_cache: Mapping[str, MoleculeEdges]):
        self.records = records
        self.molecule_cache = molecule_cache

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[MoleculeEdges, MoleculeEdges, int]:
        first, second, label = self.records[index]
        return self.molecule_cache[first], self.molecule_cache[second], label


def collate_pairs(
    samples: list[tuple[MoleculeEdges | MoleculeGraph, MoleculeEdges | MoleculeGraph, int]],
    *,
    cross_edge_density: float = 1.0,
    cross_edge_seed: int = 42,
) -> tuple[DrugPairBatch, torch.Tensor]:
    """数据和标签按同一药对顺序排列，传给模型前不做原子补位。"""
    pairs = [(left, right) for left, right, _ in samples]
    labels = torch.tensor([label for _, _, label in samples])
    batch = DrugPairBatch.from_pairs(pairs, cross_edge_density=cross_edge_density, cross_edge_seed=cross_edge_seed)
    return batch, labels


def make_loader(records, cache, settings, *, shuffle=False, model_args=None):
    dataset = DrugPairDataset(records, cache)
    model_args = model_args or {}
    # Top-K 在每轮传播时选边，数据组批只准备原子和化学键。
    density = 1.0 if model_args.get("cross_edge_selection") == "topk" else model_args.get("cross_edge_density", 1.0)
    collate = partial(collate_pairs, cross_edge_density=density,
                      cross_edge_seed=model_args.get("cross_edge_seed", 42))
    return DataLoader(dataset, batch_size=settings["batch_size"], shuffle=shuffle,
                      num_workers=settings["num_workers"], collate_fn=collate)
