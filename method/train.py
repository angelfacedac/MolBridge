"""训练时只按验证集选权重，测试时从磁盘加载所选权重。"""

import csv
import hashlib
import json
import math
import random
import subprocess
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from statistics import mean
from tempfile import mkdtemp

import numpy as np
import torch
import yaml

from .cut_analysis import PredictorCuts, compare_cuts, describe_brics, record_pretraining
from .counterfactual import experiment as counterfactual
from .counterfactual.extraction import subgraph_loader
from .counterfactual.policy import CutPolicy
from .counterfactual.wl import WLGraphs
from .data import make_loader, prepare_molecule_cache, read_pairs
from .data.brics import brics_graphs
from .discounted_reward import discounted_reward_loss
from .expected_reward import expected_reward_loss
from .fixed_cuts import fixed_loader, greedy_masks
from .isolated_reward import exclude_group, grouped_loader, isolated_path, reward_ids
from .metrics import batch_loss, score_predictions, write_predictions
from .model import MolBridge, assemble_pair
from .rloo import RLOO_FIELDS, greedy_batch, joint_rloo_batch, rloo_batch
from .stages import (
    check_context, load_policy, load_rewards, resolve_stages, reward_partition, sha256, stage_config, stage_path,
)
from .policy import BridgePolicy, SingleBridgePolicy, UnifiedBridgePolicy


POLICY_TYPES = {
    "sequential": BridgePolicy,
    "soft_then_hard": SingleBridgePolicy,
    "unified_softmax": UnifiedBridgePolicy,
}


def write_json(path, values):
    path.write_text(json.dumps(values, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def split_hashes(folder, splits):
    hashes = {}
    for split in splits:
        path = folder / f"{split}.csv"
        hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def learning_rate(epoch, *, peak_lr, epochs, warmup_epochs):
    """轮号从 1 开始，沿用 C24 搜索时实际执行的预热和余弦时序。"""
    if epoch <= warmup_epochs:
        return peak_lr * epoch / warmup_epochs
    # 预热结束后的第一轮仍用峰值，也允许只运行一轮的小规模检查。
    decay_start = warmup_epochs + 1
    if epoch == decay_start:
        return peak_lr
    angle = math.pi * (epoch - decay_start) / (epochs - decay_start)
    return peak_lr * 0.5 * (1 + math.cos(angle))


def update_weights(net, optimizer, loss, clip_norm):
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), clip_norm, error_if_nonfinite=True)
    optimizer.step()


def train_soft_epoch(model, policy, loader, optimizer, policy_optimizer, device, *, clip_norm):
    """共享一次分类损失反传，边权可导，两个网络分别裁剪梯度。"""
    model.train()
    policy.train()
    total_loss = 0.0
    for pairs, labels in loader:
        pairs, labels = pairs.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        policy_optimizer.zero_grad(set_to_none=True)
        graph = policy.soft_graph(pairs, assemble_pair(pairs))
        loss = batch_loss(model(pairs, graph), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm, error_if_nonfinite=True)
        torch.nn.utils.clip_grad_norm_(policy.parameters(), clip_norm, error_if_nonfinite=True)
        optimizer.step()
        if pairs.bridges.size(1):
            policy_optimizer.step()
        total_loss += loss.item() * len(labels)
    return total_loss / len(loader.dataset)


def train_policy_epoch(model, policy, loader, optimizer, device, *, clip_norm, positive_reward_scale=1.0):
    """预测器保持固定。每个药对单独算收益，和该药对的采样路径配对。"""
    model.eval()
    model.zero_grad(set_to_none=True)
    policy.train()
    reward_sum = cut_count = 0.0
    for pairs, labels in loader:
        pairs, labels = pairs.to(device), labels.to(device)
        if pairs.bridges.size(1) == 0:
            continue  # 这一批全部无桥，没有可学习的动作。
        optimizer.zero_grad(set_to_none=True)
        full = assemble_pair(pairs)
        path = policy(pairs, full, sample=True)
        # 折扣为 1，中间各步的损失相消。用同一个关闭 Dropout 的预测器评分。
        with torch.no_grad():
            before = batch_loss(model(pairs, full), labels, reduction="none")
            after = batch_loss(model(pairs, path.graph), labels, reduction="none")
            # /4 逐药对调整整个回合的净收益。直接 STOP 时前后图相同，收益仍为零。
            reward = before - after
            if positive_reward_scale != 1.0:
                reward = torch.where(reward > 0, reward * positive_reward_scale, reward)
        loss = -(reward * path.log_prob).mean()
        update_weights(policy, optimizer, loss, clip_norm)
        reward_sum += reward.sum().item()
        cut_count += path.removed.sum().item()
    return reward_sum / len(loader.dataset), cut_count / len(loader.dataset)


def train_expected_reward_epoch(model, policy, loader, optimizer, device, *, clip_norm):
    """固定预测器。区分试删、采样路径的实际收益和反传用的期望收益。"""
    model.eval()
    model.zero_grad(set_to_none=True)
    policy.train()
    reward_sum = expected_sum = 0.0
    cut_count = trial_count = 0
    for pairs, labels in loader:
        if pairs.bridges.size(1) == 0:
            continue
        optimizer.zero_grad(set_to_none=True)
        loss, reward, cuts, trials = expected_reward_loss(model, policy, pairs.to(device), labels.to(device))
        update_weights(policy, optimizer, loss, clip_norm)
        reward_sum += reward.sum().item()
        cut_count += cuts.sum().item()
        expected_sum -= loss.item() * len(labels)
        trial_count += trials
    n = len(loader.dataset)
    return reward_sum / n, cut_count / n, expected_sum / n, trial_count


def update_predictor(model, pairs, labels, optimizer, clip_norm, policy, cuts):
    optimizer.zero_grad(set_to_none=True)
    scores = model(pairs) if policy is None else model(pairs, cuts.apply(policy, pairs))
    loss = batch_loss(scores, labels)
    update_weights(model, optimizer, loss, clip_norm)
    return loss.item() * len(labels)


def train_epoch(model, loader, optimizer, device, *, clip_norm, policy=None, cuts=None):
    model.train()
    if policy is not None:
        if cuts is None:
            cuts = PredictorCuts(device)
        policy.eval()
        policy.zero_grad(set_to_none=True)
    total_loss = 0.0
    for pairs, labels in loader:
        total_loss += update_predictor(model, pairs.to(device), labels.to(device), optimizer, clip_norm, policy, cuts)
    return total_loss / len(loader.dataset)


def train_alternating_epoch(model, policy, loader, optimizer, policy_optimizer, device, *,
                            clip_norm, strategy, predictor_cuts):
    """每批先采样一次更新预测器，再独立采样更新策略。/9 逐步评分，/14 只比较最终图。"""
    rloo = strategy.get("estimator") == "rloo"
    total_loss = 0.0
    totals = torch.zeros(len(RLOO_FIELDS) if rloo else 3, device=device, dtype=torch.float64)
    for pairs, labels in loader:
        pairs, labels = pairs.to(device), labels.to(device)
        model.train()
        policy.eval()
        policy_optimizer.zero_grad(set_to_none=True)
        # PredictorCuts 在 no_grad 下采样，只用最终图训练预测器。
        total_loss += update_predictor(model, pairs, labels, optimizer, clip_norm, policy, predictor_cuts)

        if pairs.bridges.size(1) == 0:
            if rloo:
                totals[3] += len(labels)  # 每个药对只有一种最终图。
            continue  # 整批都没有可选动作，仍保留上面的预测器更新。
        model.eval()
        model.zero_grad(set_to_none=True)
        policy.train()
        # 用刚更新的同一份预测器权重给完整图和重新采样的路径评分。
        if rloo:
            loss, stats = joint_rloo_batch(model, policy, pairs, labels, strategy["rloo_k"])
        else:
            loss, reward, cuts, returns = discounted_reward_loss(model, policy, pairs, labels, strategy["discount"])
            stats = torch.stack((reward.sum(), cuts.sum(), returns.sum()))
        update_weights(policy, policy_optimizer, loss, clip_norm)
        totals += stats
    n = len(loader.dataset)
    return total_loss / n, *(totals / n).tolist()


@torch.inference_mode()
def evaluate(model, loader, device, *, policy=None, soft=False, collect_probabilities=False):
    model.eval()
    if policy is not None:
        policy.eval()
    greedy = PredictorCuts(device)
    scores, labels = [], []
    for pairs, target in loader:
        pairs = pairs.to(device)
        if policy is None:
            scores.append(model(pairs))
        else:
            graph = policy.soft_graph(pairs, assemble_pair(pairs)) if soft else greedy.apply(policy, pairs)
            scores.append(model(pairs, graph))
        labels.append(target.to(device))
    metrics, predictions, probabilities = score_predictions(
        torch.cat(scores), torch.cat(labels), collect_probabilities=collect_probabilities
    )
    if policy is not None and not soft:
        metrics["immediate_stop_rate_if_eligible"] = greedy.stop_rate
    return metrics, predictions, probabilities


def prepare_splits(data_root, folder, splits, num_classes):
    records = {split: read_pairs(folder / f"{split}.csv", num_classes) for split in splits}
    smiles = (smiles for rows in records.values() for first, second, _ in rows for smiles in (first, second))
    return records, prepare_molecule_cache(data_root, smiles)


def evaluate_checkpoint(path, data_root, device, *, output_dir=None, fixed_masks=None, expected=None):
    # 同一个入口用于训练结束时测试和日后重新评分，输出行序与原 CSV 对齐。
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if expected is not None:
        check_context(saved, expected, path)
        if "weights" not in saved:
            raise ValueError(f"仅测试需要第三阶段的 best.pt，当前文件为 {path}")
    folder = data_root / saved["dataset"] / str(saved["fold"])
    hashes = split_hashes(folder, saved["test_splits"])
    # 先核验全部测试文件，避免较晚的划分核验失败时留下前一划分的输出。
    hash_file = path.parent / "split_hashes.json"
    if hash_file.is_file():
        expected = json.loads(hash_file.read_text(encoding="utf-8"))
        for split, digest in hashes.items():
            if digest != expected.get(split):
                raise ValueError(f"{folder / (split + '.csv')} 的 SHA-256 与 {hash_file} 记录不符。")
    records, cache = prepare_splits(data_root, folder, saved["test_splits"], saved["model_args"]["num_classes"])
    details = None
    if saved.get("brics") or "restored_rules" in saved:
        cache, details = brics_graphs(cache, saved.get("restored_rules", ()))
    model = MolBridge(**saved["model_args"])
    model.load_state_dict(saved["weights"])
    model.to(device)
    policy = pretrained = None
    if "policy_weights" in saved:
        # /1、/3、/4 的旧权重没有 policy_mode，仍按独立停止概率重评。
        mode = saved.get("policy_mode", "sequential")
        policy = POLICY_TYPES[mode](**saved["policy_args"])
        if mode == "soft_then_hard":
            pretrained = SingleBridgePolicy(**saved["policy_args"]).to(device)
            pretrained.load_state_dict(saved["pretrain_policy_weights"])
        policy.load_state_dict(saved["policy_weights"])
        policy.to(device)
    if output_dir is None:
        output_dir = Path(mkdtemp(prefix="eval-", dir=path.resolve().parent))
    results = {}
    if "wl_policy" in saved:
        cutter = CutPolicy().to(device).eval()
        cutter.load_state_dict(saved["wl_policy"])
        graphs = WLGraphs(cache, device)
    for split, rows in records.items():
        if "subgraph_policy" in saved:
            loader = subgraph_loader(saved["subgraph_policy"], WLGraphs(cache, device), rows, saved,
                                     output_dir, split)
        elif "wl_policy" in saved:
            loader = counterfactual.cut_loader(cutter, graphs, rows, saved, output_dir, split)
        else:
            loader = make_loader(rows, cache, saved)
        if details is not None:
            stats = describe_brics(rows, details, output_dir / f"{split}_cuts.jsonl")
            write_json(output_dir / f"{split}_cut_stats.json", stats)
        if policy is None:
            results[split], predictions, probabilities = evaluate(model, loader, device, collect_probabilities=True)
        else:
            if pretrained is not None:
                record_pretraining(pretrained, loader, device, output_dir / f"{split}_pretrain.jsonl")
            report, predictions, probabilities = compare_cuts(
                model, policy, loader, device, saved["seed"], output_dir / f"{split}_cuts.jsonl",
                pretrained=pretrained, fixed_masks=fixed_masks[split] if fixed_masks is not None else None,
            )
            results[split] = report["policy"]
            write_json(output_dir / f"{split}_controls.json", report)
        write_predictions(output_dir / f"{split}_predictions.csv", rows, predictions, probabilities)
    write_json(output_dir / "metrics.json", {"epoch": saved["epoch"], "scores": results, "split_sha256": hashes})
    print(f"评估目录 {output_dir}\n{results}", flush=True)
    return results


def set_learning_rate(optimizer, epoch, peak_lr, epochs, warmup_epochs):
    lr = learning_rate(epoch, peak_lr=peak_lr, epochs=epochs, warmup_epochs=warmup_epochs)
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def isolated_epoch(policy, judges, loader, device, strategy, clip_norm, optimizer=None):
    """第二阶段。训练采样，验证贪心，按药对统计最终收益和实际删边数。"""
    training = optimizer is not None
    policy.train(training)
    total = torch.zeros(4, device=device, dtype=torch.float64)
    with torch.set_grad_enabled(training):
        for pairs, labels, groups in loader:
            if not pairs.bridges.size(1):
                continue  # 无桥药对计入分母，收益和删边数均为零。
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss, reward, cuts, returns = isolated_path(
                policy, judges, pairs.to(device), labels.to(device), groups,
                sample=training, discount=strategy["discount"],
            )
            if training:
                update_weights(policy, optimizer, loss, clip_norm)
            total += torch.stack((reward.sum(), cuts.sum(), returns.sum(), (cuts > 0).sum()))
    return (total / len(loader.dataset)).tolist()


def rloo_epoch(policy, judges, loader, device, strategy, clip_norm, optimizer=None):
    """训练时每个药对有 K 条路径，验证时只看贪心路径。均按药对数汇总。"""
    training = optimizer is not None
    policy.train(training)
    total = torch.zeros(len(RLOO_FIELDS) if training else 5, device=device, dtype=torch.float64)
    for pairs, labels, groups in loader:
        if not pairs.bridges.size(1):
            if training:
                total[3] += len(labels)  # 无桥药对的 K 条路径都得到同一张完整图。
            continue
        pairs, labels = pairs.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss, stats = rloo_batch(policy, judges, pairs, labels, groups, strategy["rloo_k"])
            update_weights(policy, optimizer, loss, clip_norm)
            total += stats
        else:
            total += greedy_batch(policy, judges, pairs, labels, groups)
    if training:
        return (total / len(loader.dataset)).tolist()
    reward, cuts, rate = (total[:3] / len(loader.dataset)).tolist()
    stopped, eligible = total[3:].tolist()
    return [reward, cuts, rate, stopped / eligible if eligible else None]


def fit_isolated_policy(config, judges, loaders, directory, device, context):
    """只用贪心路径的最终收益选策略，不让采样收益或首步折扣收益参与选模。"""
    settings, strategy = config["training"], config["policy"]
    torch.manual_seed(settings["seed"])
    policy = UnifiedBridgePolicy(**strategy["model"]).to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    rloo = strategy.get("estimator") == "rloo"
    if rloo:
        context = {**context, "policy_estimator": "rloo", "rloo_k": strategy["rloo_k"]}
    run_epoch = rloo_epoch if rloo else isolated_epoch
    best, best_epoch = -math.inf, 0
    with (directory / "policy_history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        if rloo:
            writer.writerow(["epoch", "lr", *RLOO_FIELDS,
                             "val_reward", "val_cuts", "val_cut_rate", "val_stop_rate_if_eligible"])
        else:
            writer.writerow(["epoch", "lr", "sample_reward", "sample_cuts", "sample_return", "sample_cut_rate",
                             "val_reward", "val_cuts", "val_cut_rate"])
        for epoch in range(1, settings["epochs"] + 1):
            lr = set_learning_rate(optimizer, epoch, settings["lr"], settings["epochs"], settings["warmup_epochs"])
            sampled = run_epoch(policy, judges, loaders["train"], device, strategy, settings["clip_norm"], optimizer)
            val = run_epoch(policy, judges, loaders["val"], device, strategy, settings["clip_norm"])
            if not rloo:
                val = [val[0], val[1], val[3]]  # 旧版验证日志不记录首步累计回报。
            reward, cuts = val[:2]
            if not all(math.isfinite(x) for x in [*sampled, *val] if x is not None):
                raise FloatingPointError("策略训练或验证收益出现非有限值。")
            writer.writerow([epoch, lr, *sampled, *val])
            stream.flush()
            print(f"policy epoch={epoch} val_reward={reward:.6f} val_cuts={cuts:.3f}", flush=True)
            if reward > best:
                best, best_epoch = reward, epoch
                temporary = directory / "policy.tmp"
                torch.save({**context, "policy_mode": strategy["mode"], "policy_objective": strategy["objective"],
                            "policy_weights": policy.state_dict(), "policy_args": strategy["model"],
                            "policy_epoch": epoch, "val_reward": reward}, temporary)
                temporary.replace(directory / "policy.pt")
            if settings["patience"] and epoch - best_epoch >= settings["patience"]:
                break
    return {"epoch": best_epoch, "val_reward": best}


def fit_rewards(config, dataset, fold, records, cache, groups, root, directory, device):
    """第一阶段。每个进程只写自己的组，完成选模后才发布 split_info.json。"""
    settings = config["training"]
    labels = set(range(config["datasets"][dataset]["num_classes"]))
    results = {}
    for k in config["stages"]["reward"]["groups"]:
        subset = {key: exclude_group(records[key], groups, k) for key in ("train", "val")}
        if not subset["train"] or not subset["val"]:
            raise ValueError(f"排除药物组 {k} 后训练集或验证集为空")
        dest = root / f"reward-{k}"
        dest.mkdir()  # 同一组已启动或已完成时，拒绝覆盖。
        print(f"reward-{k} train={len(subset['train'])} val={len(subset['val'])} output={dest}", flush=True)
        results[dest.name] = fit_predictor(
            config, dataset, fold, dest, device,
            make_loader(subset["train"], cache, settings, shuffle=True),
            make_loader(subset["val"], cache, settings), strategy=None,
        )
        write_json(dest / "split_info.tmp", {
            "excluded_group": k, "train": len(subset["train"]), "val": len(subset["val"]),
            "missing_train_labels": sorted(labels - {r.label for r in subset["train"]}),
            "plan_sha256": sha256(root / "reward_plan.json"), "checkpoint_sha256": sha256(dest / "best.pt"),
            "run": str(directory.parent.resolve()),
        })
        (dest / "split_info.tmp").replace(dest / "split_info.json")
    return results


def train_policy_stage(config, records, cache, groups, root, directory, device, context):
    """第二阶段。从第一阶段目录恢复各组预测器和奖励掩码，仅更新策略。"""
    judges, seen_labels = load_rewards(root, config["policy"]["reward_groups"], device, records["train"], groups)
    loaders, mask_stats = {}, {}
    for key in ("train", "val"):
        ids = reward_ids(records[key], groups, seen_labels)
        mask_stats[key] = {
            "masked_sides": sum(pair.count(-1) for pair in ids),
            "both_masked_pairs": ids.count((-1, -1)),
        }
        loaders[key] = grouped_loader(records[key], cache, config["training"], ids, shuffle=(key == "train"))
    write_json(directory / "reward_mask.json", mask_stats)
    return fit_isolated_policy(config, judges, loaders, directory, device, context)


def train_stages(config, dataset, fold, data_root, directory, device):
    """只执行选定的阶段。拆开或连续执行均通过同一份入选权重交接。"""
    stages = config["stages"]
    steps = stages["train"]
    if not steps:
        path = stage_path(stages["predictor"]["checkpoint"], fold)
        expected = dict(dataset=dataset, fold=fold, policy_objective="isolated_reinforce")
        return evaluate_checkpoint(path, data_root, device, output_dir=directory, expected=expected)

    spec = config["datasets"][dataset]
    folder = data_root / dataset / str(fold)
    hashes = split_hashes(folder, ("train", "val"))
    context = dict(dataset=dataset, fold=fold, num_classes=spec["num_classes"], training_hashes=hashes)
    write_json(directory / "split_hashes.json", hashes)
    records, cache = prepare_splits(data_root, folder, ("train", "val"), spec["num_classes"])

    if steps[0] <= 2:
        reward_cfg = stage_config(config, "reward")
        external = stages["reward"]["checkpoint_dir"]
        root = stage_path(external, fold) if external else directory
        groups = reward_partition(root, context, records, reward_cfg, create=1 in steps)
        if 1 in steps:
            results = fit_rewards(reward_cfg, dataset, fold, records, cache, groups, root, directory, device)
            if steps[-1] == 1:
                return results
        selection = train_policy_stage(
            stage_config(config, "policy"), records, cache, groups, root, directory, device, context,
        )
        if steps[-1] == 2:
            return {"policy": selection}

    # 第三阶段。只依赖入选的策略，预测器仍从头训练。
    path = directory / "policy.pt" if 2 in steps else stage_path(stages["policy"]["checkpoint"], fold)
    policy, frozen = load_policy(path, context, device)
    config = stage_config(config, "predictor")
    settings = config["training"]
    frozen.update(seed=settings["seed"], sample_for_predictor=False)
    write_json(directory / "split_hashes.json", {**hashes, **split_hashes(folder, spec["test_splits"])})
    if not config.get("validation_only"):
        tests, test_cache = prepare_splits(data_root, folder, spec["test_splits"], spec["num_classes"])
        records.update(tests)
        cache.update(test_cache)
    masks = {name: greedy_masks(policy, make_loader(rows, cache, settings), device)
             for name, rows in records.items()}
    torch.save(masks, directory / "fixed_cuts.pt")
    del policy
    selection = fit_predictor(
        config, dataset, fold, directory, device,
        fixed_loader(records["train"], cache, settings, masks["train"], shuffle=True),
        fixed_loader(records["val"], cache, settings, masks["val"]), strategy=None, frozen=frozen,
    )
    if config.get("validation_only"):
        return {"val": selection}
    return evaluate_checkpoint(directory / "best.pt", data_root, device, output_dir=directory, fixed_masks=masks)


def train_counterfactual(config, dataset, fold, data_root, directory, device):
    """策略阶段只读原 train。冻结后用原 train 全量训练，在原 val 选预测器。"""
    spec, settings = config["datasets"][dataset], config["training"]
    options = config["counterfactual"]
    folder = data_root / dataset / str(fold)
    hashes = split_hashes(folder, ["train"])
    write_json(directory / "split_hashes.json", hashes)
    context = dict(dataset=dataset, fold=fold, num_classes=spec["num_classes"], train_sha256=hashes["train"])
    records, cache = prepare_splits(data_root, folder, ["train"], spec["num_classes"])
    mode = options.get("mode", "pair")
    needs_graphs = 1 in options["stages"] or mode in ("pair", "subgraphs")
    graphs = WLGraphs(cache, device) if needs_graphs else None
    if 1 in options["stages"]:
        path, stats = counterfactual.learn(config, records["train"], graphs, context, directory)
        if 2 not in options["stages"]:
            return {"policy": stats}
    else:
        path = options["checkpoint"]
    policy, frozen = counterfactual.frozen_policy(
        path, context, device, mode, exploration=options.get("exploration"), seed=settings["seed"]
    )
    hashes.update(split_hashes(folder, ["val", *spec["test_splits"]]))
    write_json(directory / "split_hashes.json", hashes)
    val, val_cache = prepare_splits(data_root, folder, ["val"], spec["num_classes"])
    if mode == "subgraphs":
        train_loader = subgraph_loader(policy, graphs, records["train"], settings, directory, "train")
        val_loader = subgraph_loader(policy, WLGraphs(val_cache, device), val["val"], settings, directory, "val")
    elif mode == "pair":
        train_loader = counterfactual.cut_loader(policy, graphs, records["train"], settings, directory,
                                                "train", shuffle=True)
        val_loader = counterfactual.cut_loader(policy, WLGraphs(val_cache, device), val["val"], settings,
                                              directory, "val")
    else:
        def loader(rows, cache, split):
            cut, details = brics_graphs(cache, frozen["restored_rules"])
            stats = describe_brics(rows, details, directory / f"{split}_cuts.jsonl")
            write_json(directory / f"{split}_cut_stats.json", stats)
            return make_loader(rows, cut, settings, shuffle=split == "train")

        train_loader = loader(records["train"], cache, "train")
        val_loader = loader(val["val"], val_cache, "val")
    selection = fit_predictor(config, dataset, fold, directory, device, train_loader, val_loader,
                              strategy=None, frozen=frozen)
    if config.get("validation_only"):
        return {"val": selection}
    return evaluate_checkpoint(directory / "best.pt", data_root, device, output_dir=directory)


def train_fold(config, dataset, fold, data_root, directory, device):
    directory.mkdir()
    if "counterfactual" in config:
        return train_counterfactual(config, dataset, fold, data_root, directory, device)
    strategy = config.get("policy")
    if strategy and strategy.get("objective") == "isolated_reinforce":
        return train_stages(config, dataset, fold, data_root, directory, device)

    spec, settings = config["datasets"][dataset], config["training"]
    folder = data_root / dataset / str(fold)
    write_json(directory / "split_hashes.json", split_hashes(folder, ["train", "val", *spec["test_splits"]]))
    records, cache = prepare_splits(data_root, folder, ("train", "val"), spec["num_classes"])
    if config.get("brics"):
        cache, _ = brics_graphs(cache)
    selection = fit_predictor(
        config, dataset, fold, directory, device,
        make_loader(records["train"], cache, settings, shuffle=True),
        make_loader(records["val"], cache, settings), strategy=strategy,
    )
    if config.get("validation_only"):
        return {"val": selection}
    return evaluate_checkpoint(directory / "best.pt", data_root, device, output_dir=directory)


def fit_predictor(config, dataset, fold, directory, device, train_loader, valid_loader, *, strategy, frozen=None):
    """从头训练预测器，/10 的最终权重另存冻结策略，/11 记录固定切分方式。"""
    spec = config["datasets"][dataset]
    settings = config["training"]
    model_args = {**config["model"], "num_classes": spec["num_classes"]}
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    model = MolBridge(**model_args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    pretrain = strategy["pretrain_epochs"] if strategy is not None else 0
    mode = strategy.get("mode", "sequential") if strategy is not None else None
    two_stage = mode == "soft_then_hard"
    sequential = strategy is not None and not two_stage
    objective = strategy.get("objective", "reinforce") if strategy else None
    all_actions = objective == "expected_immediate_reward"
    alternating = objective in ("discounted_reinforce", "alternating_reinforce")
    rloo = alternating and strategy.get("estimator") == "rloo"
    sample_for_predictor = sequential and strategy.get("sample_for_predictor", False)
    # 每折只创建一次，给预测器采样不消耗 Dropout 和数据打乱的随机数。
    predictor_rng = None
    if sample_for_predictor:
        predictor_rng = torch.Generator(device=device).manual_seed(settings["seed"] + 1)
    policy = policy_optimizer = None
    if two_stage:
        policy = SingleBridgePolicy(**strategy["model"]).to(device)
    best_f1, best_epoch = -1.0, 0
    with (directory / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        columns = ["epoch", "lr", "train_loss", "val_loss", "val_accuracy", "val_macro_f1"]
        if strategy:
            columns.extend(["policy_lr", "sample_reward", "sample_cuts"])
        if sequential:
            columns.extend(["train_cut_rate", "val_stop_rate"])
        if all_actions:
            columns.extend(["expected_reward", "trial_cuts"])
        stats_fields = ()
        if alternating:
            stats_fields = RLOO_FIELDS[2:] if rloo else ("sample_return",)
            columns.extend(stats_fields)
        writer.writerow(columns)
        for epoch in range(1, settings["epochs"] + 1):
            soft = two_stage and epoch <= pretrain
            lr = policy_lr = loss = reward = cuts = train_cut_rate = None
            expected_reward = trial_cuts = None
            policy_stats = [None] * len(stats_fields)
            if not two_stage or soft:
                lr = set_learning_rate(optimizer, epoch, settings["lr"],
                                       pretrain if soft else settings["epochs"], settings["warmup_epochs"])
            if strategy and epoch == pretrain + 1:
                if two_stage:
                    # 继承预训练最后一轮。预测器随后不再更新，策略另存一份供同权重对照。
                    model.requires_grad_(False).eval()
                    model.zero_grad(set_to_none=True)
                    pretrain_weights = deepcopy(policy.state_dict())
                    record_pretraining(policy, valid_loader, device, directory / "val_pretrain.jsonl")
                else:
                    # 逐步删边策略延迟初始化，保持完整图预训练的随机数顺序。
                    policy = POLICY_TYPES[mode](**strategy["model"]).to(device)
            if policy is not None and epoch in (1, pretrain + 1):
                # 软删边和 REINFORCE 各自从零动量、第一轮预热开始。
                policy_optimizer = torch.optim.AdamW(
                    policy.parameters(), lr=strategy["lr"], weight_decay=settings["weight_decay"]
                )

            if soft:
                policy_lr = set_learning_rate(policy_optimizer, epoch, strategy["lr"], pretrain,
                                              settings["warmup_epochs"])
                loss = train_soft_epoch(model, policy, train_loader, optimizer, policy_optimizer, device,
                                        clip_norm=settings["clip_norm"])
            elif policy is None:
                loss = train_epoch(model, train_loader, optimizer, device, clip_norm=settings["clip_norm"])
            else:
                policy_lr = set_learning_rate(policy_optimizer, epoch - pretrain, strategy["lr"],
                                              settings["epochs"] - pretrain, settings["warmup_epochs"])
                if sequential:
                    predictor_cuts = PredictorCuts(device, generator=predictor_rng)
                if alternating:
                    loss, reward, cuts, *policy_stats = train_alternating_epoch(
                        model, policy, train_loader, optimizer, policy_optimizer, device,
                        clip_norm=settings["clip_norm"], strategy=strategy, predictor_cuts=predictor_cuts,
                    )
                elif all_actions:
                    reward, cuts, expected_reward, trial_cuts = train_expected_reward_epoch(
                        model, policy, train_loader, policy_optimizer, device, clip_norm=settings["clip_norm"],
                    )
                else:
                    reward, cuts = train_policy_epoch(
                        model, policy, train_loader, policy_optimizer, device, clip_norm=settings["clip_norm"],
                        positive_reward_scale=strategy.get("positive_reward_scale", 1.0),
                    )
                if sequential:
                    if not alternating:
                        loss = train_epoch(model, train_loader, optimizer, device, clip_norm=settings["clip_norm"],
                                           policy=policy, cuts=predictor_cuts)
                    train_cut_rate = predictor_cuts.cut_pairs.item() / len(train_loader.dataset)
            metrics, _, _ = evaluate(model, valid_loader, device, policy=policy, soft=soft)
            extra = [policy_lr, reward, cuts] if strategy else []
            if sequential:
                extra.extend([train_cut_rate, metrics.get("immediate_stop_rate_if_eligible")])
            if all_actions:
                extra.extend([expected_reward, trial_cuts])
            extra.extend(policy_stats)
            if not all(math.isfinite(value) for value in [loss, *metrics.values(), *extra] if value is not None):
                raise FloatingPointError("训练或验证指标出现非有限值。")
            score = metrics["macro_f1"]
            writer.writerow([epoch, lr, loss, metrics["loss"], metrics["accuracy"], score, *extra])
            stream.flush()
            progress = (f"lr={lr:.6g} train_loss={loss:.4f}" if loss is not None
                        else f"policy_lr={policy_lr:.6g} reward={reward:.6g}")
            print(f"fold={fold} epoch={epoch} {progress} val_macro_f1={score:.4f}", flush=True)
            if epoch <= pretrain:
                continue  # 预训练只记录验证曲线，进入硬删边阶段后才参与选模。
            if score > best_f1:
                best_f1, best_epoch = score, epoch
                saved = {
                    "weights": model.state_dict(), "model_args": model_args, "epoch": epoch,
                    "val_macro_f1": score, "dataset": dataset, "fold": fold,
                    "test_splits": spec["test_splits"], "batch_size": settings["batch_size"],
                    "num_workers": settings["num_workers"],
                }
                if config.get("brics"):
                    saved["brics"] = True
                if frozen is not None:
                    saved.update(frozen)
                if policy is not None:
                    saved.update(policy_mode=mode, policy_weights=policy.state_dict(), policy_args=strategy["model"],
                                 seed=settings["seed"], sample_for_predictor=sample_for_predictor,
                                 policy_objective=objective)
                    if rloo:
                        saved.update(policy_estimator="rloo", rloo_k=strategy["rloo_k"])
                if two_stage:
                    saved.update(pretrain_epoch=pretrain, pretrain_policy_weights=pretrain_weights)
                temporary = directory / "best.tmp"
                torch.save(saved, temporary)
                temporary.replace(directory / "best.pt")
                del saved
            if settings["patience"] and epoch - best_epoch >= settings["patience"]:
                break
    return {"macro_f1": best_f1, "epoch": best_epoch}


def code_revision():
    root = Path(__file__).resolve().parents[1]
    def git(*args):
        return subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(root), *args], text=True, stderr=subprocess.DEVNULL
        ).strip()
    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def train(config, dataset, folds, data_root, output_root, device, *, config_dir=None):
    if "counterfactual" in config:
        config = counterfactual.resolve(config, dataset, folds, config_dir or Path.cwd())
    settings = config["training"]
    if settings["epochs"] < 1 or settings["batch_size"] < 1 or settings["patience"] < 0:
        raise ValueError("epochs 和 batch_size 必须为正数，patience 必须为非负数。")
    if not 0 <= settings["warmup_epochs"] < settings["epochs"]:
        raise ValueError("warmup_epochs 必须非负且小于 epochs。")
    if (not all(math.isfinite(settings[key]) for key in ("lr", "weight_decay", "clip_norm"))
            or settings["lr"] <= 0 or settings["weight_decay"] < 0 or settings["clip_norm"] <= 0):
        raise ValueError("lr 和 clip_norm 必须为有限正数，weight_decay 必须为有限非负数。")
    strategy = config.get("policy")
    brics = config.get("brics", False)
    if not isinstance(brics, bool):
        raise ValueError("brics 必须为布尔值")
    if brics and strategy is not None:
        raise ValueError("BRICS 固定切分要求 policy 为 null")
    steps = config.get("stages", {}).get("train", [1, 2, 3])
    if steps != [1, 2, 3] and (strategy or {}).get("objective") != "isolated_reinforce":
        raise ValueError("分阶段执行要求 policy.objective 为 isolated_reinforce")
    if strategy is not None or brics:
        if config["model"].get("use_learned_graph", True) or config["model"].get("pair_readout") != "concat":
            raise ValueError("删桥实验要求关闭学习图并采用 concat 读出")
    if strategy is not None:
        pretrain = strategy["pretrain_epochs"]
        if type(pretrain) is not int or not 0 <= pretrain < settings["epochs"] - settings["warmup_epochs"]:
            raise ValueError("pretrain_epochs 必须为非负整数，剩余轮数必须大于策略预热轮数")
        if not math.isfinite(strategy["lr"]) or strategy["lr"] <= 0:
            raise ValueError("策略学习率必须为有限正数")
        mode = strategy.get("mode", "sequential")
        if mode not in POLICY_TYPES:
            raise ValueError(f"policy.mode 可选 {', '.join(POLICY_TYPES)}")
        sample_for_predictor = strategy.get("sample_for_predictor", False)
        if not isinstance(sample_for_predictor, bool):
            raise ValueError("sample_for_predictor 必须为布尔值")
        if sample_for_predictor and mode != "unified_softmax":
            raise ValueError("sample_for_predictor 仅用于 unified_softmax 策略")
        objective = strategy.get("objective", "reinforce")
        estimator = strategy.get("estimator", "discounted")
        if estimator not in ("discounted", "rloo"):
            raise ValueError("policy.estimator 只支持 discounted 和 rloo")
        alternating_rloo = objective == "alternating_reinforce"
        if alternating_rloo and (estimator != "rloo" or pretrain or not sample_for_predictor):
            raise ValueError("alternating_reinforce 要求 estimator=rloo、pretrain_epochs=0、sample_for_predictor=true")
        if estimator == "rloo":
            if objective != "isolated_reinforce" and not alternating_rloo:
                raise ValueError("rloo 要求 isolated_reinforce 或 alternating_reinforce")
            if strategy["model"].get("max_cuts", 4) is not None:
                raise ValueError("rloo 要求 max_cuts: null")
            k = strategy.get("rloo_k", 16)
            if type(k) is not int or k < 2:
                raise ValueError("policy.rloo_k 必须是至少为 2 的整数")
            strategy = {**strategy, "rloo_k": k, "discount": None}
            config = {**config, "policy": strategy}
            if alternating_rloo:
                # 只保留实际生效的配置，避免把 /10 的阶段或分组写进 /14 的运行记录。
                strategy.pop("reward_groups", None)
                config.pop("stages", None)
        if objective not in ("reinforce", "expected_immediate_reward", "discounted_reinforce",
                             "isolated_reinforce", "alternating_reinforce"):
            raise ValueError(f"未知 policy.objective: {objective}")
        if strategy["model"].get("max_cuts", 4) is None and objective != "isolated_reinforce" and not alternating_rloo:
            raise ValueError("max_cuts: null 仅用于单侧隔离奖励或每批交替的 RLOO")
        if objective == "isolated_reinforce":
            if mode != "unified_softmax" or sample_for_predictor or pretrain:
                raise ValueError("isolated_reinforce 要求 unified_softmax、sample_for_predictor=false、pretrain_epochs=0")
            if type(strategy.get("reward_groups")) is not int or strategy["reward_groups"] < 2:
                raise ValueError("reward_groups 必须是至少为 2 的整数")
        elif objective != "reinforce" and not sample_for_predictor:
            raise ValueError(f"policy.objective={objective} 要求 unified_softmax 且 sample_for_predictor 为 true")
        if estimator == "discounted" and objective in ("discounted_reinforce", "isolated_reinforce"):
            discount = strategy.get("discount")
            if type(discount) not in (int, float) or not 0 <= discount <= 1:
                raise ValueError("policy.discount 必须是 0 到 1 之间的数")
        scale = strategy.get("positive_reward_scale", 1.0)
        if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
            raise ValueError("positive_reward_scale 必须为有限正数")
        if mode != "sequential" and scale != 1.0:
            raise ValueError("只有 sequential 策略支持调整 positive_reward_scale")
        if objective == "isolated_reinforce":
            config = {**config, "stages": resolve_stages(config, folds, config_dir or Path.cwd())}
        with torch.random.fork_rng(devices=[]):
            if mode == "soft_then_hard":
                if pretrain <= settings["warmup_epochs"]:
                    raise ValueError("软删边预训练轮数必须大于预热轮数")
                if "max_cuts" in strategy["model"]:
                    raise ValueError("单桥策略每个有桥的药对固定切一条，请移除 max_cuts")
            if objective != "isolated_reinforce" or 2 in config["stages"]["train"]:
                POLICY_TYPES[mode](**strategy["model"])
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    output_root.mkdir(parents=True, exist_ok=True)
    prefix = f"{dataset}-{datetime.now():%Y%m%d-%H%M%S}-"
    directory = Path(mkdtemp(prefix=prefix, dir=output_root))
    print(f"训练目录 {directory}", flush=True)
    resolved_config = deepcopy(config)
    resolved_config.update(dataset=dataset, device=str(device), data_root=str(data_root.resolve()),
                           output_root=str(output_root.resolve()))
    resolved_config["datasets"][dataset]["folds"] = list(folds)
    (directory / "config.yml").write_text(
        yaml.safe_dump(resolved_config, allow_unicode=True, sort_keys=False), encoding="utf-8",
    )
    write_json(directory / "run.json", {
        "config": config, "dataset": dataset, "folds": folds, "device": str(device),
        "data_root": str(data_root), "torch_version": str(torch.__version__), "code": code_revision(),
    })
    results = {}
    for fold in folds:
        results[fold] = train_fold(config, dataset, fold, data_root, directory / f"fold-{fold}", device)
    means = {split: {} for split in results[folds[0]]}
    for split, metrics in results[folds[0]].items():
        for metric in metrics:
            scores = [row[split][metric] for row in results.values() if row[split][metric] is not None]
            means[split][metric] = mean(scores) if scores else None
    write_json(directory / "summary.json", {"folds": results, "mean": means})
