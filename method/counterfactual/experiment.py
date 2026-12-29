"""OPT-004/15～17 的回合训练、策略权重和用于 MGRM 的固定切法。"""

import csv
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from ..cut_analysis import describe_cuts
from ..data import DrugPairDataset
from ..fixed_cuts import fixed_loader
from ..stages import check_context
from .extraction import PARAMETERS
from .pgpe import search_subgraphs
from .policy import CutPolicy, PairStates, update_policy
from .ridge import Proxy
from .rule_search import search_rules


def resolve(config, dataset, folds, base):
    options = dict(config["counterfactual"])
    mode = options.get("mode", "pair")
    if mode not in ("pair", "global_rules", "random_rules", "subgraphs"):
        raise ValueError("未知的 counterfactual.mode")
    if dataset != "Deng" or list(folds) != [0]:
        raise ValueError("/15～17 使用 Deng 第 0 折")
    if config.get("brics") or config.get("policy") or config.get("stages"):
        raise ValueError("/15～17 不能混用旧策略或固定 BRICS 切分")
    if config["model"].get("use_learned_graph", True) or config["model"].get("pair_readout") != "concat":
        raise ValueError("/15～17 的预测器要求关闭学习图并使用 concat 读出")
    steps = options.setdefault("stages", [1, 2])
    if steps not in ([1], [2], [1, 2]):
        raise ValueError("/15～17 stages 必须为 [1]、[2] 或 [1, 2]")
    if mode == "subgraphs":
        exploration = options.setdefault("exploration", "shared")
        if exploration not in ("shared", "independent", "random"):
            raise ValueError("未知的 /17 exploration")
        if exploration == "random" and steps != [2]:
            raise ValueError("等量随机对照请用 --stages 2 并提供共享探索权重")
        if 1 in steps:
            sigma = options.setdefault("sigma", 0.05)
            if type(sigma) not in (float, int) or not math.isfinite(sigma) or sigma <= 0:
                raise ValueError("/17 需要有限正数 --sigma")
    if 1 in steps:
        if options.get("checkpoint"):
            raise ValueError("复用策略权重时请只选 --stages 2")
        if type(options.get("episodes")) is not int or options["episodes"] < 1:
            raise ValueError("需要指定正整数 --episodes")
        if mode != "pair":
            paths = options.setdefault("paths", 4)
            if type(paths) is not int or paths < 1:
                raise ValueError("/16、/17 需要正整数 --paths")
        lr = options.get("lr")
        if mode == "random_rules":
            if lr is not None:
                raise ValueError("随机规则对照不使用 --policy-lr")
        elif type(lr) not in (float, int) or not math.isfinite(lr) or lr <= 0:
            raise ValueError("需要指定有限正数 --policy-lr")
    else:
        if not options.get("checkpoint"):
            raise ValueError("单独训练预测器时需要 --policy-checkpoint")
        path = (base / options["checkpoint"]).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        options = dict(stages=steps, checkpoint=str(path))
        if mode != "pair":
            options["mode"] = mode
        if mode == "subgraphs":
            options["exploration"] = exploration
    return {**config, "counterfactual": options}


def meta_indices(records, num_classes):
    """复现 Deng/0/meta_split。只从原 train 中取 1/5，按标签分层，保留行序。"""
    y = np.array([r.label for r in records])
    counts = np.bincount(y, minlength=num_classes)
    if counts.min() < 2:
        raise ValueError("每一类至少需要两条样本，才能同时覆盖 Train 和 Meta")
    quota = np.maximum(1, counts // 5)
    target = (len(y) + 4) // 5
    if quota.sum() > target:
        raise ValueError("Meta 样本不足以按比例覆盖所有类别")
    while quota.sum() < target:
        deficit = np.where(quota < counts - 1, counts - 5 * quota, -np.inf)
        quota[deficit.argmax()] += 1
    rng = np.random.default_rng(42)
    mask = np.zeros(len(y), dtype=bool)
    for label, n in enumerate(quota):
        mask[rng.permutation(np.flatnonzero(y == label))[:n]] = True
    a, b = np.flatnonzero(~mask), np.flatnonzero(mask)

    def keys(indices):
        return {tuple(sorted(records[i][:2])) for i in indices}

    if keys(a) & keys(b):
        raise ValueError("Train 与 Meta 存在重叠药对")
    return a, b


def _cut_stats(states, trace):
    eligible = states.size > 0
    stop = (trace.final[eligible] == 0).mean() if eligible.any() else None
    return {"stop_rate": None if stop is None else float(stop),
            "mean_cuts": np.count_nonzero(trace.action) / len(trace.final)}


def learn(config, records, graphs, context, directory):
    settings, options = config["training"], config["counterfactual"]
    device, classes = graphs.device, context["num_classes"]
    fit_idx, meta_idx = meta_indices(records, classes)
    split = dict(seed=42, source_sha256=context["train_sha256"],
                 train=fit_idx.tolist(), meta=meta_idx.tolist())
    (directory / "meta_split.json").write_text(json.dumps(split) + "\n", encoding="utf-8")
    if options.get("mode", "pair") != "pair":
        search = search_subgraphs if options["mode"] == "subgraphs" else search_rules
        return search(options, settings["seed"], graphs, [records[i] for i in fit_idx],
                      [records[i] for i in meta_idx], context, directory)
    train = PairStates(graphs, [records[i] for i in fit_idx], settings["batch_size"])
    meta = PairStates(graphs, [records[i] for i in meta_idx], settings["batch_size"])
    y = torch.tensor([r.label for r in records], device=device)
    labels = F.one_hot(y[fit_idx], classes).double()
    targets = y[meta_idx]
    torch.manual_seed(settings["seed"])
    generator = torch.Generator(device=device).manual_seed(settings["seed"] + 1)
    policy = CutPolicy().to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=options["lr"])
    proxy = Proxy(device)

    def save_policy(updates):
        path = directory / f"policy-{updates:04d}.pt"
        torch.save(dict(**context, episode=updates, wl_policy=policy.state_dict()), path)
        return path

    save_policy(0)
    with (directory / "policy_history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["episode", "policy_step", "meta_ce", "train_stop_rate", "train_mean_cuts",
                         "meta_stop_rate", "meta_mean_cuts", "states", "actions", "grad_norm", "seconds"])
        for episode in range(1, options["episodes"] + 1):
            start = perf_counter()
            trace = train.rollout(policy, generator)
            greedy = meta.rollout(policy)
            trials = train.alternatives(policy, trace, generator)
            loss, returns = proxy.evaluate(train, meta, labels, targets, trace, greedy.final, trials)
            norm = update_policy(policy, optimizer, train, trace, returns)
            stats = _cut_stats(train, trace)
            seconds = perf_counter() - start
            writer.writerow([episode, episode - 1, loss, *stats.values(), *_cut_stats(meta, greedy).values(),
                             len(trace.pair), len(trials.action), norm, seconds])
            stream.flush()
            # CSV 记录产生本回合切法的策略，权重按已完成的更新次数编号。
            path = save_policy(episode)
            print(f"episode={episode} meta_ce={loss:.8f} mean_cuts={stats['mean_cuts']:.3f} "
                  f"stop={stats['stop_rate']:.4f} grad={norm:.3g} seconds={seconds:.1f}", flush=True)
    return path, dict(updates=episode, meta_ce_before_update=loss, **stats)


def cut_loader(policy, graphs, rows, settings, directory, split, *, shuffle=False):
    """把 BRICS 局部编号转成与 fixed_loader 一致的两侧掩码。"""
    pairs = PairStates(graphs, rows, settings["batch_size"])
    trace = pairs.rollout(policy)
    masks = torch.from_numpy((trace.final[:, None] & pairs.bits[None, 1:]) != 0)
    selections = []
    for (a, b, _), mask in zip(rows, masks):
        left, right = graphs.graphs[a], graphs.graphs[b]
        edges = torch.cat([left.bridges, right.bridges + len(left.features)])
        selections.append(edges[mask[:len(edges)]].tolist())
    stats = describe_cuts(DrugPairDataset(rows, graphs.graphs), selections,
                          directory / f"{split}_cuts.jsonl", uncapped=True)
    (directory / f"{split}_cut_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return fixed_loader(rows, graphs.graphs, settings, masks, shuffle=shuffle)


def frozen_policy(path, context, device, mode="pair", *, exploration=None, seed=42):
    saved = torch.load(Path(path), map_location="cpu", weights_only=True)
    check_context(saved, context, path)
    if saved.get("mode", "pair") != mode:
        raise ValueError("切分权重与当前策略模式不一致")
    if mode == "subgraphs":
        expected = "shared" if exploration == "random" else exploration
        check_context(saved, dict(exploration=expected), path)
        center = saved["center"]
        if center.shape != (PARAMETERS,) or not torch.isfinite(center).all():
            raise ValueError("子图策略的中心参数形状或数值异常")
        policy = dict(exploration=exploration, center=center, seed=seed)
        return policy, dict(subgraph_policy=policy, policy_episode=saved["episode"])
    if mode != "pair":
        rules = [key for key, keep in zip(saved["rules"], saved["restore"], strict=True) if keep]
        return None, dict(restored_rules=rules, policy_episode=saved["episode"])
    policy = CutPolicy()
    policy.load_state_dict(saved["wl_policy"])
    return policy.to(device).eval(), dict(wl_policy=saved["wl_policy"], policy_episode=saved["episode"])
