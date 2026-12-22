"""固定同一个预测器，比较策略删边、完整图和两侧分别等量的随机删边。"""

import json
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import mean, stdev

import networkx as nx
import torch

from .metrics import score_predictions
from .model import assemble_pair
from .policy import cut_bridges


def matched_random_cuts(batch, removed, generator):
    """每条桥边抽一个随机数，分侧取排名前 k 的边，k 由该药对该侧的策略决定。"""
    start = batch.bridges[:, :, 0]
    left = (start >= 0) & (start < batch.left_lengths[:, None])
    right = start >= batch.left_lengths[:, None]
    keys = torch.rand(start.shape, device=start.device, generator=generator, dtype=torch.float64)
    chosen = torch.zeros_like(removed)
    for side in (left, right):
        count = (removed & side).sum(dim=1, keepdim=True)
        rank = keys.masked_fill(~side, torch.inf).argsort(dim=1).argsort(dim=1)
        chosen |= side & (rank < count)
    return chosen


def describe_cuts(dataset, selections, path):
    """编号还原到各分子内部，方便核查同一种药更换配对对象时的切分位置。"""
    cache = dataset.molecule_cache

    @lru_cache(maxsize=None)
    def component_sizes(smiles, cuts):
        graph = nx.Graph()
        graph.add_edges_from(cache[smiles].bond_index.t().tolist())  # 自环保留孤立原子。
        for i, j in cuts:
            graph.remove_edge(i, j)
        return sorted((len(c) for c in nx.connected_components(graph)), reverse=True)

    partners, patterns = defaultdict(set), defaultdict(set)
    size_counts, cut_counts = Counter(), Counter()
    eligible = immediate_stop = 0
    with path.open("w", encoding="utf-8") as stream:
        for (a, b, _), selected in zip(dataset.records, selections, strict=True):
            split = len(cache[a].features)
            cuts_a = tuple((i, j) for i, j in selected if i < split)
            cuts_b = tuple((i - split, j - split) for i, j in selected if i >= split)
            cut_counts[len(selected)] += 1
            if len(cache[a].bridges) + len(cache[b].bridges):
                eligible += 1
                immediate_stop += int(not selected)
            row = {}
            for key, drug, other, cuts in (("left", a, b, cuts_a), ("right", b, a, cuts_b)):
                sizes = component_sizes(drug, cuts)
                size_counts.update(sizes)
                row[key] = {"smiles": drug, "cuts": cuts, "component_sizes": sizes}
                if len(cache[drug].bridges):
                    partners[drug].add(other)
                    patterns[drug].add(cuts)
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")

    multiple = [drug for drug, others in partners.items() if len(others) > 1]
    return {
        "pairs": len(selections), "pairs_with_bridges": eligible,
        "immediate_stop_rate_if_eligible": immediate_stop / eligible if eligible else None,
        "cuts_per_pair": dict(sorted(cut_counts.items())),
        "component_sizes": dict(sorted(size_counts.items())),
        "singleton_fraction": size_counts[1] / sum(size_counts.values()),
        "drugs_with_bridges_and_multiple_partners": len(multiple),
        "drugs_with_different_cuts": sum(len(patterns[drug]) > 1 for drug in multiple),
    }


@torch.inference_mode()
def compare_cuts(model, policy, loader, device, seed, trace_path):
    model.eval()
    policy.eval()
    seeds = [seed + k for k in range(10)]
    generators = [torch.Generator(device=device).manual_seed(s) for s in seeds]
    labels_by_batch, full_scores, policy_scores, selections = [], [], [], []
    random_scores = [[] for _ in seeds]
    for batch, labels in loader:
        pairs = batch.to(device)
        graph = assemble_pair(pairs)
        path = policy(pairs, graph)
        labels_by_batch.append(labels.to(device))
        full_scores.append(model(pairs, graph))
        policy_scores.append(model(pairs, path.graph))
        selections.extend(edges[mask].tolist() for edges, mask in zip(batch.bridges, path.removed.cpu()))
        for scores, generator in zip(random_scores, generators):
            mask = matched_random_cuts(pairs, path.removed, generator)
            scores.append(model(pairs, cut_bridges(graph, pairs.bridges, mask)))

    targets = torch.cat(labels_by_batch)

    def evaluate_batches(batches):
        return score_predictions(torch.cat(batches), targets, collect_probabilities=True)

    # 每次重复先拼齐整个测试集再算指标，不平均概率，也不按批次平均 F1。
    metrics, predictions, probabilities = evaluate_batches(policy_scores)
    repeats = [evaluate_batches(scores)[0] for scores in random_scores]
    summary = {}
    for key in metrics:
        values = [row[key] for row in repeats if row[key] is not None]
        summary[key] = {"mean": mean(values) if values else None, "std": stdev(values) if len(values) > 1 else None}
    report = {
        "policy": metrics, "full": evaluate_batches(full_scores)[0],
        "random": {"seeds": seeds, "summary": summary, "repeats": repeats},
        "diagnostics": describe_cuts(loader.dataset, selections, trace_path),
    }
    return report, predictions, probabilities
