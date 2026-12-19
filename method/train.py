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
from statistics import mean, stdev
from tempfile import mkdtemp

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .data import make_loader, prepare_molecule_cache, read_pairs
from .local_pairs import LocalPairModel, training_log_prior
from .metrics import classification_metrics, ranking_metrics, write_predictions
from .model import MolBridge


def write_json(path, values):
    path.write_text(json.dumps(values, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def split_hashes(folder, splits):
    hashes = {}
    for split in splits:
        path = folder / f"{split}.csv"
        hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def batch_loss(scores, labels):
    if scores.shape[1] == 1:
        return F.binary_cross_entropy_with_logits(scores[:, 0], labels.float())
    return F.cross_entropy(scores, labels)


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


def train_epoch(model, loader, optimizer, device, *, clip_norm):
    model.train()
    total_loss = 0.0
    for pairs, labels in loader:
        pairs, labels = pairs.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        if isinstance(model, LocalPairModel):
            loss = model.backward_local_loss(pairs, labels)
        else:
            loss = batch_loss(model(pairs), labels)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm, error_if_nonfinite=True)
        optimizer.step()
        total_loss += loss.item() * len(labels)
    return total_loss / len(loader.dataset)


@torch.inference_mode()
def evaluate_rules(model, loader, device, rules, log_prior, *, collect_probabilities=False):
    """同一批局部得分只算一次。基线使用 None，局部模型按各规则分别统计。"""
    model.eval()
    labels = []
    predictions = {key: [] for key in rules}
    losses = {key: 0.0 for key in rules}
    batches = {key: [] for key in rules}
    for pairs, target in loader:
        labels.extend(target.tolist())
        pairs, target = pairs.to(device), target.to(device)
        outputs = {None: model(pairs)} if log_prior is None else model(pairs, log_prior, rules)
        for key in rules:
            scores = outputs[key]
            losses[key] += batch_loss(scores, target).item() * len(target)
            predicted = (scores[:, 0] > 0).long() if scores.shape[1] == 1 else scores.argmax(dim=1)
            predictions[key].extend(predicted.cpu().tolist())
            if collect_probabilities:
                if scores.shape[1] == 1:
                    positive = scores[:, 0].sigmoid()
                    probabilities = torch.stack((1 - positive, positive), dim=1)
                else:
                    probabilities = scores.softmax(dim=1)
                batches[key].append(probabilities.cpu())

    results = {}
    for key in rules:
        metrics = classification_metrics(labels, predictions[key])
        metrics["loss"] = losses[key] / len(labels)
        probabilities = None
        if collect_probabilities:
            probabilities = torch.cat(batches[key]).numpy()
            metrics.update(ranking_metrics(labels, probabilities))
        results[key] = metrics, predictions[key], probabilities
    return results


def evaluate(model, loader, device, *, collect_probabilities=False):
    return evaluate_rules(model, loader, device, [None], None,
                          collect_probabilities=collect_probabilities)[None]


def prepare_splits(data_root, folder, splits, num_classes, graph_mapping=None):
    records = {split: read_pairs(folder / f"{split}.csv", num_classes) for split in splits}
    smiles = (smiles for rows in records.values() for first, second, _ in rows for smiles in (first, second))
    if graph_mapping is None:
        return records, prepare_molecule_cache(data_root, smiles)

    # 只替换本次取出的图。原药对、标签、预测 CSV 和磁盘缓存均保留原始身份。
    sources = {drug: graph_mapping[drug] for drug in set(smiles)}
    cache = prepare_molecule_cache(data_root, sources.values())
    return records, {drug: cache[source] for drug, source in sources.items()}


def evaluate_checkpoint(path, data_root, device, *, output_dir=None):
    # 同一个入口用于训练结束时测试和日后重新评分，输出行序与原 CSV 对齐。
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("validation_only"):
        raise ValueError("请先用 --finish 按验证集选出唯一的学习率和规则，再评估 best.pt")
    folder = data_root / saved["dataset"] / str(saved["fold"])
    hashes = split_hashes(folder, saved["test_splits"])
    # 先核验全部测试文件，避免较晚的划分核验失败时留下前一划分的输出。
    hash_file = path.parent / "split_hashes.json"
    if hash_file.is_file():
        expected = json.loads(hash_file.read_text(encoding="utf-8"))
        for split, digest in hashes.items():
            if digest != expected.get(split):
                raise ValueError(f"{folder / (split + '.csv')} 的 SHA-256 与 {hash_file} 记录不符。")
    records, cache = prepare_splits(
        data_root, folder, saved["test_splits"], saved["model_args"]["num_classes"], saved.get("graph_mapping")
    )
    rule = saved.get("rule")
    log_prior = saved["log_prior"].to(device) if rule else None
    model_cls = LocalPairModel if rule else MolBridge
    model = model_cls(**saved["model_args"])
    model.load_state_dict(saved["weights"])
    model.to(device)
    if output_dir is None:
        output_dir = Path(mkdtemp(prefix="eval-", dir=path.resolve().parent))
    results = {}
    for split, rows in records.items():
        loader = make_loader(rows, cache, saved)
        results[split], predictions, probabilities = evaluate_rules(
            model, loader, device, [rule], log_prior, collect_probabilities=True
        )[rule]
        write_predictions(output_dir / f"{split}_predictions.csv", loader.dataset.records, predictions, probabilities)
    write_json(output_dir / "metrics.json", {"epoch": saved["epoch"], "rule": rule, "scores": results, "split_sha256": hashes})
    print(f"评估目录 {output_dir}\n{results}", flush=True)
    return results


def train_fold(config, dataset, fold, data_root, directory, device, *, rules=(None,), validation_only=False,
               graph_mapping=None):
    spec = config["datasets"][dataset]
    settings = config["training"]
    model_args = {**config["model"], "num_classes": spec["num_classes"]}
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    folder = data_root / dataset / str(fold)
    records, cache = prepare_splits(data_root, folder, ("train", "val"), spec["num_classes"], graph_mapping)
    train_loader = make_loader(records["train"], cache, settings, shuffle=True)
    valid_loader = make_loader(records["val"], cache, settings)
    if rules == (None,):
        model = MolBridge(**model_args).to(device)
        log_prior = None
    else:
        model = LocalPairModel(**model_args).to(device)
        log_prior = training_log_prior([row.label for row in records["train"]], spec["num_classes"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    best = {}
    directory.mkdir()
    splits = ["train", "val"] if validation_only else ["train", "val", *spec["test_splits"]]
    hashes = split_hashes(folder, splits)
    write_json(directory / "split_hashes.json", hashes)
    with (directory / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "lr", "train_loss", "val_loss", "val_accuracy", "val_macro_f1", "rule"])
        for epoch in range(1, settings["epochs"] + 1):
            lr = learning_rate(epoch, peak_lr=settings["lr"], epochs=settings["epochs"],
                               warmup_epochs=settings["warmup_epochs"])
            for group in optimizer.param_groups:
                group["lr"] = lr
            loss = train_epoch(model, train_loader, optimizer, device, clip_norm=settings["clip_norm"])
            validation = evaluate_rules(model, valid_loader, device, rules, log_prior)
            for rule, (metrics, _, _) in validation.items():
                if not all(math.isfinite(value) for value in [loss, *metrics.values()]):
                    raise FloatingPointError("训练或验证指标出现非有限值。")
                score = metrics["macro_f1"]
                writer.writerow([epoch, lr, loss, metrics["loss"], metrics["accuracy"], score, rule])
                if rule in best and score <= best[rule]["val_macro_f1"]:
                    continue
                # 同一训练过程可有四个不同的最佳轮次，各自只保留首次最高分。
                filename = f"best-{rule}.pt" if validation_only else "best.pt"
                best[rule] = {"epoch": epoch, "val_macro_f1": score, "checkpoint": filename}
                saved = {
                    "weights": model.state_dict(), "model_args": model_args, **best[rule],
                    "dataset": dataset, "fold": fold, "test_splits": spec["test_splits"],
                    "batch_size": settings["batch_size"], "num_workers": settings["num_workers"],
                }
                if rule is not None:
                    saved.update(rule=rule, log_prior=log_prior.cpu(), peak_lr=settings["lr"],
                                 validation_only=validation_only)
                if graph_mapping is not None:
                    saved.update(graph_mapping=graph_mapping, graph_shuffle_seed=config["graph_shuffle_seed"])
                temporary = directory / "best.tmp"
                torch.save(saved, temporary)
                temporary.replace(directory / filename)
            stream.flush()
            scores = " ".join(f"{key or 'val_macro_f1'}={v[0]['macro_f1']:.6f}" for key, v in validation.items())
            print(f"fold={fold} epoch={epoch} lr={lr:.6g} train_loss={loss:.4f} {scores}", flush=True)
            if settings["patience"] and epoch - max(row["epoch"] for row in best.values()) >= settings["patience"]:
                break
    if validation_only:
        return best
    # 释放训练模型和优化器占用的显存，再加载验证集选中的权重。
    del model, optimizer, train_loader, valid_loader, cache
    return evaluate_checkpoint(directory / "best.pt", data_root, device, output_dir=directory)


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


def new_run(config, dataset, folds, data_root, output_root, device):
    settings = config["training"]
    if settings["epochs"] < 1 or settings["batch_size"] < 1 or settings["patience"] < 0:
        raise ValueError("epochs 和 batch_size 必须为正数，patience 必须为非负数。")
    if not 0 <= settings["warmup_epochs"] < settings["epochs"]:
        raise ValueError("warmup_epochs 必须非负且小于 epochs。")
    if (not all(math.isfinite(settings[key]) for key in ("lr", "weight_decay", "clip_norm"))
            or settings["lr"] <= 0 or settings["weight_decay"] < 0 or settings["clip_norm"] <= 0):
        raise ValueError("lr 和 clip_norm 必须为有限正数，weight_decay 必须为有限非负数。")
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
    return directory


def summarize(directory, results):
    first = next(iter(results.values()))
    means = {split: {} for split in first}
    stds = {split: {} for split in first}
    for split, metrics in first.items():
        for metric in metrics:
            scores = [row[split][metric] for row in results.values() if row[split][metric] is not None]
            means[split][metric] = mean(scores) if scores else None
            stds[split][metric] = stdev(scores) if len(scores) > 1 else None
    write_json(directory / "summary.json", {"folds": results, "mean": means, "sample_std": stds})


def train(config, dataset, folds, data_root, output_root, device):
    directory = new_run(config, dataset, folds, data_root, output_root, device)
    results = {}
    for fold in folds:
        results[fold] = train_fold(config, dataset, fold, data_root, directory / f"fold-{fold}", device)
    summarize(directory, results)
