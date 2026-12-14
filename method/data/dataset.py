"""按 CSV 行序读取药对，用药物 ID 或分子图组批。"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

from .molecule import MoleculeEdges, MoleculeGraph
from .pair import DrugPairBatch


class DrugPair(NamedTuple):
    smile_1: str
    smile_2: str
    label: int


def read_pairs(path: str | Path, num_classes: int | None = None) -> list[DrugPair]:
    """按 CSV 行序读取两侧 SMILES 和标签。"""
    if num_classes is not None and num_classes < 1:
        raise ValueError("num_classes 必须大于零")
    # 单输出二分类同样接受 0 和 1 两个标签。
    label_count = 2 if num_classes == 1 else num_classes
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
            if label < 0 or (label_count is not None and label >= label_count):
                raise ValueError(f"{location} 标签 {label} 超出有效类别范围")
            first = (row["smile_1"] or "").strip()
            second = (row["smile_2"] or "").strip()
            if not first or not second:
                raise ValueError(f"{location} 药物标识不能为空")
            records.append(DrugPair(first, second, label))
    if not records:
        raise ValueError(f"{path} 没有药对记录")
    return records


def build_drug_ids(train: Sequence[DrugPair]) -> dict[str, int]:
    """两列共享一张表。编号从 1 开始，0 留给训练中未见的药。"""
    drugs = {drug for left, right, _ in train for drug in (left, right)}
    return {drug: index for index, drug in enumerate(sorted(drugs), start=1)}


def make_id_loader(records, drug_ids, settings, *, shuffle=False):
    """SMILES 仅用于查表，每对药物对应两个整数。"""
    pairs = torch.tensor([[drug_ids.get(a, 0), drug_ids.get(b, 0)] for a, b, _ in records])
    labels = torch.tensor([label for _, _, label in records])
    return DataLoader(TensorDataset(pairs, labels), batch_size=settings["batch_size"],
                      shuffle=shuffle, num_workers=settings["num_workers"])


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
) -> tuple[DrugPairBatch, torch.Tensor]:
    """数据和标签按同一药对顺序排列，传给模型前不做原子补位。"""
    pairs = [(left, right) for left, right, _ in samples]
    labels = torch.tensor([label for _, _, label in samples])
    return DrugPairBatch.from_pairs(pairs), labels


def make_loader(records, cache, settings, *, shuffle=False):
    dataset = DrugPairDataset(records, cache)
    return DataLoader(dataset, batch_size=settings["batch_size"], shuffle=shuffle,
                      num_workers=settings["num_workers"], collate_fn=collate_pairs)
