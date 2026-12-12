"""统计 Deng 测试药对的跨药边密度、最短路变化和消息覆盖。"""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import yaml
from scipy.sparse.csgraph import shortest_path

from .data import prepare_molecule_cache, read_pairs
from .data.cross_edges import cross_edge_indices
from .data.molecule import MoleculeEdges


def pair_topology(
    left: MoleculeEdges, right: MoleculeEdges, densities: list[float], seed: int,
) -> dict[float, dict[str, float | None]]:
    """每项比例按一个药对计算，空分母记作 None。"""
    left_size, right_size = len(left.features), len(right.features)
    total_atoms = left_size + right_size
    bonds = np.zeros((total_atoms, total_atoms), dtype=bool)
    for graph, offset in ((left, 0), (right, left_size)):
        rows, columns = graph.bond_index.numpy() + offset
        bonds[rows, columns] = True

    original = shortest_path(bonds, directed=False, unweighted=True)
    reachable = np.triu(np.isfinite(original), k=1)
    beyond_three = reachable & (original > 3)
    reachable_count = int(reachable.sum())
    beyond_three_count = int(beyond_three.sum())

    results = {}
    for density in densities:
        first, second = cross_edge_indices(left, right, density, seed)
        if first.size:
            joint = bonds.copy()
            joint[first, left_size + second] = True
            joint[left_size + second, first] = True
            distances = shortest_path(joint, directed=False, unweighted=True)
        else:
            distances = original

        cross_distances = distances[:left_size, left_size:]
        nearest_opposite = np.concatenate((cross_distances.min(axis=1), cross_distances.min(axis=0)))
        results[density] = {
            "realized_density": first.size / (left_size * right_size),
            "shortened_ratio": float((distances[reachable] < original[reachable]).mean())
            if reachable_count else None,
            "newly_within_3": float((distances[beyond_three] <= 3).mean()) if beyond_three_count else None,
            **{f"coverage_round_{step}": float((nearest_opposite <= step).mean()) for step in (1, 2, 3)},
        }
    return results


def analyze_deng(data_root: Path, folds: list[int], densities: list[float], seed: int) -> dict:
    paths = {fold: data_root / "Deng" / str(fold) / "test.csv" for fold in folds}
    records = {fold: read_pairs(path) for fold, path in paths.items()}
    smiles = (smile for rows in records.values() for left, right, _ in rows for smile in (left, right))
    cache = prepare_molecule_cache(data_root, smiles)
    hashes = {fold: hashlib.sha256(path.read_bytes()).hexdigest() for fold, path in paths.items()}

    reports = {density: {} for density in densities}
    for fold, rows in records.items():
        results = {density: [] for density in densities}
        for left, right, _ in rows:
            for density, ratios in pair_topology(cache[left], cache[right], densities, seed).items():
                results[density].append(ratios)
        for density, ratios in results.items():
            metrics = {}
            for name in ratios[0]:
                values = [row[name] for row in ratios if row[name] is not None]
                metrics[name] = {"mean": mean(values) if values else None, "undefined_pairs": len(rows) - len(values)}
            reports[density][fold] = {"pairs": len(rows), "test_sha256": hashes[fold], "metrics": metrics}

    output = {}
    for density, fold_reports in reports.items():
        summary = {}
        for name in next(iter(fold_reports.values()))["metrics"]:
            values = [fold["metrics"][name]["mean"] for fold in fold_reports.values()
                      if fold["metrics"][name]["mean"] is not None]
            summary[name] = {"mean": mean(values) if values else None,
                             "sample_std": stdev(values) if len(values) > 1 else None}
        output[density] = {"folds": fold_reports, "summary": summary}
    return {"dataset": "Deng", "cross_edge_seed": seed, "densities": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config.yml")
    parser.add_argument("--fold", type=int, nargs="+", help="默认读取配置中的 Deng 折号")
    parser.add_argument("--density", type=float, nargs="+", default=[0.0, 0.01, 0.05, 0.2, 0.5, 1.0])
    parser.add_argument("--output", type=Path, help="将报告保存为 JSON，默认输出到标准输出")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    allowed_folds = config["datasets"]["Deng"]["folds"]
    folds = args.fold if args.fold is not None else allowed_folds
    if len(set(folds)) != len(folds) or any(fold not in allowed_folds for fold in folds):
        parser.error("折号重复或超出 Deng 的范围")
    if len(set(args.density)) != len(args.density) or any(not 0 <= p <= 1 for p in args.density):
        parser.error("密度须为 [0, 1] 内互不重复的数值")
    seed = config["model"].get("cross_edge_seed", 42)
    if type(seed) is not int or seed < 0:
        parser.error("cross_edge_seed 必须是非负整数")
    report = analyze_deng((args.config.parent / config["data_root"]).resolve(), folds, args.density, seed)
    formatted = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output is None:
        print(formatted)
    else:
        args.output.write_text(formatted + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
