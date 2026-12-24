"""固定同一个预测器，比较完整图、策略删边与对应的随机对照。"""

import json
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import mean, stdev

import networkx as nx
import torch

from .metrics import score_predictions
from .model import assemble_pair
from .policy import UnifiedBridgePolicy, cut_bridges


class PredictorCuts:
    """按药对累计实际送给预测器的切分结果，删多条边也只计一次。"""

    def __init__(self, device, *, generator=None):
        self.generator = generator
        self.cut_pairs = torch.zeros((), dtype=torch.long, device=device)
        self.eligible = torch.zeros_like(self.cut_pairs)

    @torch.no_grad()
    def apply(self, policy, pairs):
        full = assemble_pair(pairs)
        if self.generator is None:
            path = policy(pairs, full)
        else:
            # 训练预测器时使用独立的随机数流，每次都从完整图开始。
            path = policy(pairs, full, sample=True, generator=self.generator)
        self.cut_pairs += path.removed.any(dim=1).sum()
        self.eligible += (pairs.bridges[:, :, 0] >= 0).any(dim=1).sum()
        return path.graph

    @property
    def stop_rate(self):
        # 只统计有桥可删的药对，排除被迫停止的情况。
        eligible = self.eligible.item()
        return (eligible - self.cut_pairs.item()) / eligible if eligible else None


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


def describe_cuts(dataset, selections, path, *, uncapped=False):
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
    eligible = immediate_stop = exhausted = 0
    with path.open("w", encoding="utf-8") as stream:
        for (a, b, _), selected in zip(dataset.records, selections, strict=True):
            split = len(cache[a].features)
            cuts_a = tuple((i, j) for i, j in selected if i < split)
            cuts_b = tuple((i - split, j - split) for i, j in selected if i >= split)
            cut_counts[len(selected)] += 1
            total = len(cache[a].bridges) + len(cache[b].bridges)
            if total:
                eligible += 1
                immediate_stop += int(not selected)
                exhausted += int(len(selected) == total)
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
    stats = {
        "pairs": len(selections), "pairs_with_bridges": eligible,
        "immediate_stop_rate_if_eligible": immediate_stop / eligible if eligible else None,
        "cuts_per_pair": dict(sorted(cut_counts.items())),
        "component_sizes": dict(sorted(size_counts.items())),
        "singleton_fraction": size_counts[1] / sum(size_counts.values()),
        "drugs_with_bridges_and_multiple_partners": len(multiple),
        "drugs_with_different_cuts": sum(len(patterns[drug]) > 1 for drug in multiple),
    }
    if uncapped:
        # /12 只有两种结束方式。原本无桥的药对不计入停止方式的分母。
        stats.update(
            mean_cuts_per_pair=mean(map(len, selections)),
            over_four_cuts_rate=sum(len(cuts) > 4 for cuts in selections) / len(selections),
            voluntary_stop_rate_if_eligible=(eligible - exhausted) / eligible if eligible else None,
            all_bridges_cut_rate_if_eligible=exhausted / eligible if eligible else None,
        )
    return stats


def describe_brics(records, details, path):
    """按测试药对统计两侧合计数量。原图可能已包含多个连通分量。"""
    cuts = components = 0
    with path.open("w", encoding="utf-8") as stream:
        for a, b, _ in records:
            row = {"left": details[a], "right": details[b]}
            for side in row.values():
                cuts += len(side["cuts"])
                components += len(side["component_sizes"])
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    return {"pairs": len(records), "mean_cuts_per_pair": cuts / len(records),
            "mean_components_per_pair": components / len(records)}


def uniform_single_cut(bridges, generator):
    """在药对的全部有效桥边中等概率抽一条。末尾补位不参与，无桥行原样保留。"""
    valid = bridges[:, :, 0] >= 0
    n = valid.sum(1, keepdim=True)
    choice = (torch.rand(n.shape, device=n.device, generator=generator, dtype=torch.float64) * n).long()
    return valid & (torch.arange(valid.size(1), device=n.device) == choice)


@torch.inference_mode()
def record_pretraining(policy, loader, device, path):
    """按原行序记录预训练策略的集中程度。无桥时没有概率分布。"""
    policy.eval()
    with path.open("w", encoding="utf-8") as stream:
        for batch, _ in loader:
            pairs = batch.to(device)
            p = policy.log_probs(pairs, assemble_pair(pairs)).exp().cpu()
            counts = (batch.bridges[:, :, 0] >= 0).sum(1)
            for probs, n in zip(p, counts.tolist()):
                row = {"bridges": n, "max_probability": probs.max().item() if n else None,
                       "entropy": torch.special.entr(probs).sum().item() if n else None}
                stream.write(json.dumps(row, allow_nan=False) + "\n")


@torch.inference_mode()
def compare_cuts(model, policy, loader, device, seed, trace_path, *, pretrained=None, fixed_masks=None):
    """各组只改变图，预测器、样本顺序和评价口径一致。"""
    model.eval()
    policy.eval()
    scores = {"full": [], "policy": []}
    if pretrained is not None:
        pretrained.eval()
        scores.update(pretrain_soft=[], pretrain_hard=[])

    seeds = [seed + k for k in range(100 if pretrained is not None else 10)]
    generators = [torch.Generator(device=device).manual_seed(s) for s in seeds]
    random_scores = [[] for _ in seeds]
    labels_by_batch, selections = [], []
    offset = 0
    for batch, labels in loader:
        pairs = batch.to(device)
        graph = assemble_pair(pairs)
        if fixed_masks is None:
            path = policy(pairs, graph)
            removed, selected_graph = path.removed, path.graph
        else:
            removed = fixed_masks[offset:offset + len(labels), :pairs.bridges.size(1)].to(device)
            selected_graph = cut_bridges(graph, pairs.bridges, removed)
            offset += len(labels)
        labels_by_batch.append(labels)
        scores["full"].append(model(pairs, graph).cpu())
        scores["policy"].append(model(pairs, selected_graph).cpu())
        if pretrained is not None:
            scores["pretrain_soft"].append(model(pairs, pretrained.soft_graph(pairs, graph)).cpu())
            scores["pretrain_hard"].append(model(pairs, pretrained(pairs, graph).graph).cpu())
        selections.extend(edges[mask].tolist() for edges, mask in zip(batch.bridges, removed.cpu()))
        for batches, generator in zip(random_scores, generators):
            if pretrained is None:
                mask = matched_random_cuts(pairs, removed, generator)
            else:
                mask = uniform_single_cut(pairs.bridges, generator)
            batches.append(model(pairs, cut_bridges(graph, pairs.bridges, mask)).cpu())

    # 每次重复先拼齐整个测试集再算指标，不平均概率，也不按批次平均 F1。
    targets = torch.cat(labels_by_batch)
    full, original, _ = score_predictions(torch.cat(scores["full"]), targets, collect_probabilities=True)
    original_correct = torch.tensor(original) == targets

    def evaluate_batches(batches):
        metrics, preds, probs = score_predictions(torch.cat(batches), targets, collect_probabilities=True)
        correct = torch.tensor(preds) == targets
        metrics["wrong_to_right"] = (~original_correct & correct).sum().item()
        metrics["right_to_wrong"] = (original_correct & ~correct).sum().item()
        return metrics, preds, probs

    metrics, predictions, probabilities = evaluate_batches(scores["policy"])
    full.update(wrong_to_right=0, right_to_wrong=0)
    report = {"policy": metrics, "full": full}
    if pretrained is not None:
        for name in ("pretrain_soft", "pretrain_hard"):
            report[name] = evaluate_batches(scores[name])[0]
    repeats = [evaluate_batches(batches)[0] for batches in random_scores]
    summary = {}
    for key in metrics:
        values = [row[key] for row in repeats if row[key] is not None]
        summary[key] = {"mean": mean(values) if values else None, "std": stdev(values) if len(values) > 1 else None}
    report["random"] = {"seeds": seeds, "summary": summary, "repeats": repeats}
    uncapped = isinstance(policy, UnifiedBridgePolicy) and policy.max_cuts is None
    report["diagnostics"] = describe_cuts(loader.dataset, selections, trace_path, uncapped=uncapped)
    return report, predictions, probabilities
