"""统计 Deng 测试药对的跨药边密度、最短路变化和消息覆盖。"""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
import yaml
from scipy.sparse.csgraph import shortest_path

from .data import make_loader, prepare_molecule_cache, read_pairs
from .data.cross_edges import cross_edge_indices
from .data.molecule import MoleculeEdges
from .model import MolBridge
from .train import split_hashes


def _bond_adjacency(left: MoleculeEdges, right: MoleculeEdges) -> np.ndarray:
    left_size = len(left.features)
    total_atoms = left_size + len(right.features)
    bonds = np.zeros((total_atoms, total_atoms), dtype=bool)
    for graph, offset in ((left, 0), (right, left_size)):
        rows, columns = graph.bond_index.numpy() + offset
        bonds[rows, columns] = True
    return bonds


def _joint_distances(
    bonds: np.ndarray, left_size: int, first: np.ndarray, second: np.ndarray,
) -> np.ndarray:
    joint = bonds.copy()
    joint[first, left_size + second] = True
    joint[left_size + second, first] = True
    return shortest_path(joint, directed=False, unweighted=True)


def _path_ratios(original: np.ndarray, distances: np.ndarray) -> dict[str, float | None]:
    reachable = np.triu(np.isfinite(original), k=1)
    beyond_three = reachable & (original > 3)
    return {
        "shortened_ratio": float((distances[reachable] < original[reachable]).mean())
        if reachable.any() else None,
        "newly_within_3": float((distances[beyond_three] <= 3).mean()) if beyond_three.any() else None,
    }


def pair_topology(
    left: MoleculeEdges, right: MoleculeEdges, densities: list[float], seed: int,
) -> dict[float, dict[str, float | None]]:
    """每项比例按一个药对计算，空分母记作 None。"""
    left_size, right_size = len(left.features), len(right.features)
    bonds = _bond_adjacency(left, right)
    original = shortest_path(bonds, directed=False, unweighted=True)

    results = {}
    for density in densities:
        first, second = cross_edge_indices(left, right, density, seed)
        distances = _joint_distances(bonds, left_size, first, second) if first.size else original
        cross_distances = distances[:left_size, left_size:]
        nearest_opposite = np.concatenate((cross_distances.min(axis=1), cross_distances.min(axis=0)))
        results[density] = {
            "realized_density": first.size / (left_size * right_size),
            **_path_ratios(original, distances),
            **{f"coverage_round_{step}": float((nearest_opposite <= step).mean()) for step in (1, 2, 3)},
        }
    return results


def dynamic_pair_topology(
    left: MoleculeEdges, right: MoleculeEdges,
    rounds: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> dict[str, float | None]:
    """最短路在各轮图上单独计算，覆盖率沿实际轮次累计。"""
    left_size, right_size = len(left.features), len(right.features)
    bonds = _bond_adjacency(left, right)
    original = shortest_path(bonds, directed=False, unweighted=True)
    covered = np.zeros(left_size + right_size, dtype=bool)
    metrics = {}
    for step, (edges, left_mass, right_mass) in enumerate(rounds, start=1):
        first, second = edges[:left_size, :right_size].nonzero()
        distances = _joint_distances(bonds, left_size, first, second)
        for name, value in _path_ratios(original, distances).items():
            metrics[f"{name}_round_{step}"] = value

        # 同一轮的化学键只传递上一轮已经收到的跨药信息。
        covered |= bonds[:, covered].any(axis=1)
        covered[first] = True
        covered[left_size + second] = True
        metrics[f"coverage_round_{step}"] = float(covered.mean())
        mass = np.concatenate((left_mass[:left_size], right_mass[:right_size]))
        metrics[f"retained_attention_mass_round_{step}"] = float(mass.mean())
    return metrics


def _fold_report(ratios: list[dict], test_hash: str) -> dict:
    metrics = {}
    for name in ratios[0]:
        values = [row[name] for row in ratios if row[name] is not None]
        metrics[name] = {"mean": mean(values) if values else None, "undefined_pairs": len(ratios) - len(values)}
    return {"pairs": len(ratios), "test_sha256": test_hash, "metrics": metrics}


def _summarize_densities(reports: dict) -> dict:
    output = {}
    for density, folds in reports.items():
        summary = {}
        for name in next(iter(folds.values()))["metrics"]:
            values = [fold["metrics"][name]["mean"] for fold in folds.values()
                      if fold["metrics"][name]["mean"] is not None]
            summary[name] = {"mean": mean(values) if values else None,
                             "sample_std": stdev(values) if len(values) > 1 else None}
        output[density] = {"folds": folds, "summary": summary}
    return output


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
            reports[density][fold] = _fold_report(ratios, hashes[fold])
    return {"dataset": "Deng", "cross_edge_seed": seed, "densities": _summarize_densities(reports)}


@torch.inference_mode()
def analyze_topk_deng(data_root: Path, checkpoints: list[Path], device: torch.device) -> dict:
    """用各折选中的权重重新推理，统计模型实际使用的跨药边。"""
    reports = {}
    for path in checkpoints:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["dataset"] != "Deng" or saved["test_splits"] != ["test"]:
            raise ValueError(f"{path} 须使用 Deng 的测试划分")
        model_args = saved["model_args"]
        model = MolBridge(**model_args)
        if model.topk_density is None:
            raise ValueError(f"{path} 须使用 0 < cross_edge_density < 1 的 topk 模式")
        density = model_args["cross_edge_density"]
        fold = saved["fold"]
        fold_reports = reports.setdefault(density, {})
        if fold in fold_reports:
            raise ValueError(f"密度 {density} 的第 {fold} 折重复")
        folder = data_root / saved.get("source", saved["dataset"]) / str(fold)
        test_hash = split_hashes(folder, ["test"])["test"]
        hash_path = path.parent / "split_hashes.json"
        if hash_path.is_file() and json.loads(hash_path.read_text(encoding="utf-8"))["test"] != test_hash:
            raise ValueError(f"{folder / 'test.csv'} 的 SHA-256 与权重旁的记录不符")
        records = read_pairs(folder / "test.csv", model_args["num_classes"])
        cache = prepare_molecule_cache(data_root, (smile for a, b, _ in records for smile in (a, b)))
        loader = make_loader(records, cache, saved, model_args=model_args)
        model.load_state_dict(saved["weights"])
        model.to(device).eval()

        ratios = []
        position = 0
        for batch, labels in loader:
            trace = []
            model(batch.to(device), trace=trace)
            rounds = [tuple(tensor.cpu().numpy() for tensor in step) for step in trace]
            for index, (a, b, _) in enumerate(records[position:position + len(labels)]):
                pair_rounds = [(edges[index], left[index], right[index]) for edges, left, right in rounds]
                ratios.append(dynamic_pair_topology(cache[a], cache[b], pair_rounds))
            position += len(labels)
        fold_reports[fold] = {
            **_fold_report(ratios, test_hash), "checkpoint": str(path.resolve()), "epoch": saved["epoch"],
        }
    return {"dataset": "Deng", "cross_edge_selection": "topk", "densities": _summarize_densities(reports)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config.yml")
    parser.add_argument("--fold", type=int, nargs="+", help="默认读取配置中的 Deng 折号")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--density", type=float, nargs="+", help="要统计的固定随机密度")
    selection.add_argument("--checkpoint", type=Path, nargs="+", metavar="BEST_PT", help="逐轮分析 Top-K 权重")
    parser.add_argument("--device", help="Top-K 重评使用的设备，如 cpu 或 cuda:0")
    parser.add_argument("--output", type=Path, help="将报告保存为 JSON，默认输出到标准输出")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data_root = (args.config.parent / config["data_root"]).resolve()
    if args.checkpoint:
        if args.fold is not None:
            parser.error("Top-K 的折号由权重决定")
        device = args.device or config.get("device", "auto")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        report = analyze_topk_deng(data_root, args.checkpoint, torch.device(device))
    else:
        allowed_folds = config["datasets"]["Deng"]["folds"]
        folds = args.fold if args.fold is not None else allowed_folds
        if len(set(folds)) != len(folds) or any(fold not in allowed_folds for fold in folds):
            parser.error("折号重复或超出 Deng 的范围")
        densities = args.density or [0.0, 0.01, 0.05, 0.2, 0.5, 1.0]
        if len(set(densities)) != len(densities) or any(not 0 <= p <= 1 for p in densities):
            parser.error("密度须为 [0, 1] 内互不重复的数值")
        seed = config["model"].get("cross_edge_seed", 42)
        if type(seed) is not int or seed < 0:
            parser.error("cross_edge_seed 必须是非负整数")
        report = analyze_deng(data_root, folds, densities, seed)
    formatted = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output is None:
        print(formatted)
    else:
        args.output.write_text(formatted + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
