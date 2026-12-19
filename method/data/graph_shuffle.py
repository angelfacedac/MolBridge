"""复用 INV-003/OPT-002/1 的固定分子图映射。"""

import csv
import random
from pathlib import Path


SHUFFLE_SEEDS = (1, 2, 3)


def deng_graph_mapping(folder: Path, seed: int) -> dict[str, str]:
    """原始 SMILES → 替代图的 SMILES。同一映射用于所有折的两侧药物。"""
    if type(seed) is not int or seed < 0:
        raise ValueError("graph_shuffle_seed 必须是非负整数或 null")

    # 清单里有两种药未出现在药对中。仅用两个 ID 列确定范围，不使用事件类别。
    with (folder / "drug_listxiao.csv").open(encoding="utf-8-sig", newline="") as stream:
        smiles = dict(csv.reader(stream))
    with (folder / "newddixiao-1.csv").open(encoding="utf-8-sig", newline="") as stream:
        used = {row[key] for row in csv.DictReader(stream) for key in ("d1", "d2")}
    drugs = sorted(smiles[drug] for drug in used)
    if len(drugs) < 3 or len(set(drugs)) != len(drugs):
        raise ValueError("固定打乱需要至少三种药物，且每种药物的 SMILES 必须唯一")

    # 独立随机源不改变训练随机状态。若有原地不动或两药互换，整套重抽。
    rng = random.Random(seed)
    while True:
        mapping = dict(zip(drugs, rng.sample(drugs, len(drugs))))
        if all(a != b and mapping[b] != a for a, b in mapping.items()):
            return mapping
