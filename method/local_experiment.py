"""INV-004/OPT-001：真实图搜索与固定分子图打乱对照。"""

import json
import math
from copy import deepcopy
from pathlib import Path

import torch

from .data.graph_shuffle import deng_graph_mapping
from .local_pairs import RULES
from .train import evaluate_checkpoint, new_run, split_hashes, summarize, train_fold, write_json


def search(config, data_root, output_root, device, lr=None):
    """各学习率可以独立运行。搜索只加载 train 和 val，不读取测试文件。"""
    rates = config["learning_rates"]
    if lr is not None and lr not in rates:
        raise ValueError(f"搜索学习率应在 {rates} 中")
    for peak in rates if lr is None else [lr]:
        trial = deepcopy(config)
        trial["training"]["lr"] = peak
        trial["rules"] = list(RULES)
        run = new_run(trial, "Deng", [0], data_root, output_root, device)
        best = train_fold(trial, "Deng", 0, data_root, run / "fold-0", device,
                          rules=RULES, validation_only=True)
        write_json(run / "validation.json", best)
        print(f"lr={peak} 验证结果 {best}", flush=True)


def select(config, runs: list[Path], data_root: Path):
    """严格比较同一设置下的全部候选，同分依次取较早轮次、较小学习率和靠前规则。"""
    expected = split_hashes(data_root / "Deng" / "0", ["train", "val"])
    rates = config["learning_rates"]
    seen, ranking = set(), []
    for run in runs:
        metadata = json.loads((run / "run.json").read_text(encoding="utf-8"))
        trial = metadata["config"]
        peak = trial["training"]["lr"]
        if metadata["dataset"] != "Deng" or metadata["folds"] != [0] or peak in seen:
            raise ValueError("请为每个学习率提供一次 Deng 第 0 折搜索结果")
        seen.add(peak)
        if (trial["model"] != config["model"]
                or trial["training"] != {**config["training"], "lr": peak}
                or trial["datasets"]["Deng"]["num_classes"] != config["datasets"]["Deng"]["num_classes"]):
            raise ValueError(f"{run} 与当前模型或训练配置不一致")
        folder = run / "fold-0"
        if json.loads((folder / "split_hashes.json").read_text()) != expected:
            raise ValueError(f"{run} 的训练集或验证集已改变")
        scores = json.loads((run / "validation.json").read_text())
        for rule in RULES:
            row = scores[rule]
            path = folder / row["checkpoint"]
            if not path.is_file() or not math.isfinite(row["val_macro_f1"]):
                raise ValueError(f"{run} 的 {rule} 权重或分数无效")
            ranking.append({**row, "lr": peak, "rule": rule, "checkpoint": str(path.resolve())})
    if seen != set(rates):
        raise ValueError(f"必须提供所有学习率的搜索结果 {rates}")
    return sorted(ranking, key=lambda r: (-r["val_macro_f1"], r["epoch"], r["lr"], r["rule"]))


def finish(config, runs, folds, data_root, output_root, device):
    ranking = select(config, runs, data_root)
    best = ranking[0]
    rule = best["rule"]
    selected = deepcopy(config)
    selected["training"]["lr"] = best["lr"]
    selected["rules"] = [rule]
    checkpoint = Path(best["checkpoint"])
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (not saved["validation_only"] or saved["fold"] != 0 or saved["peak_lr"] != best["lr"] or saved["rule"] != rule
            or saved["epoch"] != best["epoch"] or saved["val_macro_f1"] != best["val_macro_f1"]):
        raise ValueError("入选权重与验证记录不一致")
    run = new_run(selected, "Deng", folds, data_root, output_root, device)
    write_json(run / "selection.json", {"selected": best, "ranking": ranking})
    results = {}
    for fold in folds:
        folder = run / f"fold-{fold}"
        if fold == 0:
            # 第 0 折复用搜索权重，不重训，也不回写搜索目录。
            folder.mkdir()
            splits = ["train", "val", *saved["test_splits"]]
            write_json(folder / "split_hashes.json", split_hashes(data_root / "Deng" / "0", splits))
            saved.update(validation_only=False, checkpoint="best.pt")
            torch.save(saved, folder / "best.pt")
            results[fold] = evaluate_checkpoint(folder / "best.pt", data_root, device, output_dir=folder)
        else:
            results[fold] = train_fold(selected, "Deng", fold, data_root, folder, device, rules=(rule,))
    summarize(run, results)


def train_shuffled(config, seed, data_root, output_root, device):
    """OPT-001/2 每套映射从头训练一次，沿用 /1 选定的学习率和方式 B。"""
    mapping = deng_graph_mapping(data_root / "Deng", seed)
    trial = deepcopy(config)
    trial.update(graph_shuffle_seed=seed, rules=["B"])
    run = new_run(trial, "Deng", [0], data_root, output_root, device)
    write_json(run / "graph_mapping.json", mapping)
    scores = train_fold(trial, "Deng", 0, data_root, run / "fold-0", device,
                        rules=("B",), graph_mapping=mapping)
    summarize(run, {0: scores})
