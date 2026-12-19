"""INV-004/OPT-001/2 的独立重评。真实图和三套替代图可分机器运行。"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean, stdev
from tempfile import mkdtemp

import torch

from .data import make_loader, prepare_molecule_cache, read_pairs
from .data.graph_shuffle import SHUFFLE_SEEDS, deng_graph_mapping
from .local_pairs import LocalPairModel
from .metrics import classification_metrics
from .train import split_hashes, write_json


GROUPS = ("UU", "US", "SU", "SS")
REPEATS = 20


def third_order_ids(graph, ids):
    """以原子特征起步，用自身和邻居的多重集区分三轮邻域，所有药共用编号表。"""
    neighbors = [[] for _ in graph.features]
    for i, j in graph.bond_index.T.tolist():
        if i != j:
            neighbors[i].append(j)
    keys = [tuple(row) for row in graph.features.tolist()]
    labels = [ids.setdefault(k, len(ids)) for k in keys]
    for t in range(3):
        keys = [(t, labels[i], tuple(sorted(labels[j] for j in group)))
                for i, group in enumerate(neighbors)]
        labels = [ids.setdefault(k, len(ids)) for k in keys]
    return labels


def group_positions(train_drugs, signatures, mapping):
    """只按实际训练图统计归属。同一药里重复出现的子结构只计一种药。"""
    counts = Counter(k for drug in train_drugs for k in set(signatures[mapping[drug]]))
    positions = {}
    for drug in train_drugs:
        unique, shared = [], []
        for i, key in enumerate(signatures[mapping[drug]]):
            (unique if counts[key] == 1 else shared).append(i)
        if unique and shared:
            positions[drug] = (unique, shared)
    return positions


def common_subset(train, test, graphs, mappings):
    """先对四组可抽样药物取交集，再按原测试行号筛选药对。"""
    ids = {}
    signatures = {drug: third_order_ids(graph, ids) for drug, graph in graphs.items()}
    known = {drug for a, b, _ in train for drug in (a, b)}
    positions = {seed: group_positions(known, signatures, mapping) for seed, mapping in mappings.items()}
    eligible = known.intersection(*positions.values())
    indices = [i for i, (a, b, _) in enumerate(test) if a in eligible and b in eligible]
    if not indices:
        raise ValueError("四组没有共同满足 U/S 抽样条件的测试药对")
    return positions, indices


def sample_indices(left, right, rng):
    """每侧各抽一个 U 和 S。四个组合复用相同位置，顺序为 UU、US、SU、SS。"""
    samples = []
    for _ in range(REPEATS):
        u, s = (rng.choice(group) for group in left)
        v, t = (rng.choice(group) for group in right)
        samples.append(((u, v), (u, t), (s, v), (s, t)))
    return samples


def predict_combinations(logits, n, m, log_prior, samples):
    """每个局部配对只打分一次。按方式 B 分别读出全尺度、16 组和第 3 阶抽样。"""
    corrected = logits.log_softmax(-1) - log_prior
    grid = corrected.view(n, 4, m, 4, -1)
    full = corrected.mean(0).argmax()
    scales = grid.mean((0, 2)).argmax(-1)
    predictions = torch.cat((full.reshape(1), scales.flatten()))
    if samples is not None:
        i, j = torch.as_tensor(samples, device=logits.device).unbind(-1)
        sampled = grid[i, 3, j, 3].argmax(-1)
        predictions = torch.cat((predictions, sampled.flatten()))
    return predictions


@torch.inference_mode()
def predict(model, loader, device, log_prior, positions, indices, rng):
    """保留测试集行序，前 17 列覆盖全量药对，后续抽样列只用于共同子集。"""
    selected = set(indices)
    rows = loader.dataset.records
    results = []
    for batch, _ in loader:
        for _, left, right, block in model.projected_blocks(batch.to(device)):
            logits = model.local_logits(left, right, block)
            for z, n, m in zip(logits.split(block.counts), block.left, block.right, strict=True):
                index = len(results)
                samples = None
                if index in selected:
                    a, b, _ = rows[index]
                    samples = sample_indices(positions[a], positions[b], rng)
                results.append(predict_combinations(z, n // 4, m // 4, log_prior, samples))
    full = torch.stack([row[:17] for row in results]).cpu()
    sampled = torch.stack([results[i][17:] for i in indices]).view(len(indices), REPEATS, 4).cpu()
    return full, sampled


def summarize_predictions(rows, indices, full, sampled):
    labels = [row.label for row in rows]
    subset = [labels[i] for i in indices]
    names = ["all", *(f"{a}x{b}" for a in range(4) for b in range(4))]
    scales = {name: classification_metrics(labels, column.tolist())
              for name, column in zip(names, full.T, strict=True)}
    repeats = []
    for draw in sampled.unbind(dim=1):
        scores = {name: classification_metrics(subset, column.tolist())
                  for name, column in zip(GROUPS, draw.T, strict=True)}
        scores["UU-SS"] = {key: scores["UU"][key] - scores["SS"][key] for key in scores["UU"]}
        repeats.append(scores)
    stats = {}
    for group in repeats[0]:
        stats[group] = {}
        for metric in ("accuracy", "macro_f1"):
            values = [draw[group][metric] for draw in repeats]
            stats[group][metric] = {"mean": mean(values), "sample_std": stdev(values)}
    return {"scales": scales, "sampled": stats, "repeats": repeats}


def analyze(checkpoint, data_root, device, sampling_seed=42):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (saved["dataset"] != "Deng" or saved["fold"] != 0 or saved.get("rule") != "B"
            or saved.get("validation_only") or saved["model_args"]["num_layers"] != 3):
        raise ValueError("分析需要 Deng 第 0 折已选定方式 B 的三层局部配对权重")
    folder = data_root / "Deng"
    splits = split_hashes(folder / "0", ["train", "val", "test"])
    hashes = checkpoint.parent / "split_hashes.json"
    if hashes.is_file() and json.loads(hashes.read_text()) != splits:
        raise ValueError("数据划分与训练记录不一致")
    mappings = {seed: deng_graph_mapping(folder, seed) for seed in SHUFFLE_SEEDS}
    seed = saved.get("graph_shuffle_seed")
    if (seed is not None and seed not in mappings) or saved.get("graph_mapping") != mappings.get(seed):
        raise ValueError("权重映射与当前 Deng 数据生成的映射不一致")
    mappings[None] = {drug: drug for drug in mappings[SHUFFLE_SEEDS[0]]}
    graphs = prepare_molecule_cache(data_root, mappings[None])
    train = read_pairs(folder / "0/train.csv")
    test = read_pairs(folder / "0/test.csv")
    positions, indices = common_subset(train, test, graphs, mappings)
    cache = {drug: graphs[source] for drug, source in mappings[seed].items()}
    loader = make_loader(test, cache, saved)
    model = LocalPairModel(**saved["model_args"])
    model.load_state_dict(saved["weights"])
    model.to(device).eval()
    full, sampled = predict(model, loader, device, saved["log_prior"].to(device), positions[seed],
                            indices, random.Random(sampling_seed))
    report = summarize_predictions(test, indices, full, sampled)
    report.update(epoch=saved["epoch"], graph_shuffle_seed=seed, sampling_seed=sampling_seed,
                  checkpoint=str(checkpoint.resolve()), split_sha256=splits, test_size=len(test),
                  common_size=len(indices), common_indices=indices)
    output = Path(mkdtemp(prefix="analysis-", dir=checkpoint.parent)) / "summary.json"
    write_json(output, report)
    print(f"完整测试集 {len(test)} 条，共同子集 {len(indices)} 条，结果保存在 {output}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    analyze(args.checkpoint, args.data_root, args.device)
