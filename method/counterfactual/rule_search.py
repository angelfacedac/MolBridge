"""OPT-004/16 每轮选一套全局规则，按 Meta CE 保存最优贪心切法。"""

import csv
import json
from shutil import copyfile
from time import perf_counter

import torch

from .rules import RulePolicy, RuleScorer


def update_policy(policy, optimizer, scorer, paths, generator):
    """固定参数完成所有主路径和反事实评分，随后只更新一次。"""
    trials = policy.sample(paths, generator)
    losses = scorer(trials)
    main = trials[:, 0]
    loss = policy.loss(main, losses)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), float("inf"), error_if_nonfinite=True)
    optimizer.step()
    # 分开记录策略自己采到的组合与人为翻转动作的反事实分支。
    return main, losses[:, 0], norm.item()


def search_rules(options, seed, graphs, train, meta, context, directory):
    scorer = RuleScorer(graphs, train, meta, context["num_classes"])
    size, paths = len(scorer.order), options["paths"]
    mode = options["mode"]
    device = graphs.device
    generator = torch.Generator(device=device).manual_seed(seed + 1)
    # 反事实主路径与分支之外，每次更新后另评估一套贪心规则。
    budget = paths * (1 + size) + 1
    (directory / "rules.json").write_text(json.dumps(scorer.order, indent=2) + "\n", encoding="utf-8")
    policy = None
    if mode == "global_rules":
        torch.manual_seed(seed)
        policy = RulePolicy(size).to(device)
        optimizer = torch.optim.Adam(policy.parameters(), lr=options["lr"])

    def save(step, restore, ce):
        path = directory / f"policy-{step:04d}.pt"
        saved = dict(**context, mode=mode, episode=step, rules=scorer.order, restore=restore.tolist(), meta_ce=ce)
        if policy is not None:
            saved["rule_policy"] = policy.state_dict()
        torch.save(saved, path)
        return path

    if policy is not None:
        save(0, policy.greedy(), None)
    best_path = directory / "best_policy.pt"
    best_ce, best_step = float("inf"), 0
    with (directory / "policy_history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["episode", "meta_ce", "restore", "train_mean_cuts", "meta_mean_cuts",
                         "sample_min_ce", "sample_restore", "fits", "grad_norm", "seconds"])
        for episode in range(1, options["episodes"] + 1):
            start = perf_counter()
            if policy is None:
                # 对照组按相同总拟合数独立抽取完整规则组合，每个动作等概率。
                samples = torch.rand((budget, size), device=device, generator=generator) < 0.5
                losses = scorer(samples)
                choice = losses.argmin()
                restore, ce, norm = samples[choice], losses[choice].item(), None
            else:
                samples, losses, norm = update_policy(policy, optimizer, scorer, paths, generator)
                restore = policy.greedy()
                ce = scorer(restore[None]).item()
            path = save(episode, restore, ce)
            if ce < best_ce:
                best_ce, best_step = ce, episode
                copyfile(path, best_path)
            train_cuts, meta_cuts = scorer.mean_cuts(restore)
            winner = losses.argmin()
            elapsed = perf_counter() - start
            writer.writerow([episode, ce, restore.int().tolist(), train_cuts, meta_cuts, losses[winner].item(),
                             samples[winner].int().tolist(), budget, norm, elapsed])
            stream.flush()
            print(f"episode={episode} meta_ce={ce:.8f} restored={int(restore.sum())}/{size} "
                  f"train_cuts={train_cuts:.3f} meta_cuts={meta_cuts:.3f} seconds={elapsed:.1f}", flush=True)
    return best_path, dict(updates=options["episodes"] if policy is not None else 0,
                           best_episode=best_step, meta_ce=best_ce, fits=budget * options["episodes"])
