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
import torch.nn.functional as F
import yaml

from .data import make_loader, prepare_molecule_cache, read_pairs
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


def structure_loss(predicted, targets):
    """每个原子按元素求和，再对真实原子和传播轮次取平均。"""
    targets = targets[:, :predicted.size(1)]
    errors = F.smooth_l1_loss(predicted, targets, beta=1.0, reduction="none")
    return errors.sum(dim=-1).mean()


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


def train_epoch(model, loader, optimizer, device, *, clip_norm, structure_weight=0.0):
    model.train()
    totals = torch.zeros(3, device=device, dtype=torch.float64)
    for pairs, labels, *extra in loader:
        pairs, labels = pairs.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        if structure_weight:
            targets, = extra
            scores, counts = model(pairs, predict_structure=True)
            auxiliary = structure_loss(counts, targets.to(device))
        else:
            scores = model(pairs)
            auxiliary = scores.new_zeros(())
        ddi = batch_loss(scores, labels)
        loss = ddi + structure_weight * auxiliary
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm, error_if_nonfinite=True)
        optimizer.step()
        totals += torch.stack((loss, ddi, auxiliary)).detach().double() * len(labels)
    return (totals / len(loader.dataset)).tolist()


@torch.inference_mode()
def evaluate(model, loader, device, *, collect_probabilities=False):
    model.eval()
    predictions, labels = [], []
    probability_batches = []
    total_loss = 0.0
    for pairs, target in loader:
        pairs, target = pairs.to(device), target.to(device)
        scores = model(pairs)
        total_loss += batch_loss(scores, target).item() * len(target)
        predicted = (scores[:, 0] > 0).long() if scores.shape[1] == 1 else scores.argmax(dim=1)
        predictions.extend(predicted.cpu().tolist())
        labels.extend(target.cpu().tolist())
        if collect_probabilities:
            if scores.shape[1] == 1:
                positive = scores[:, 0].sigmoid()
                probabilities = torch.stack((1 - positive, positive), dim=1)
            else:
                probabilities = scores.softmax(dim=1)
            probability_batches.append(probabilities.cpu())
    metrics = classification_metrics(labels, predictions)
    metrics["loss"] = total_loss / len(labels)
    probabilities = None
    if collect_probabilities:
        probabilities = torch.cat(probability_batches).numpy()
        metrics.update(ranking_metrics(labels, probabilities))
    return metrics, predictions, probabilities


def prepare_splits(data_root, folder, splits, num_classes, *, labels=None):
    records = {split: read_pairs(folder / f"{split}.csv", num_classes, labels=labels) for split in splits}
    smiles = (smiles for rows in records.values() for first, second, _ in rows for smiles in (first, second))
    return records, prepare_molecule_cache(data_root, smiles)


def evaluate_checkpoint(path, data_root, device, *, output_dir=None):
    # 同一个入口用于训练结束时测试和日后重新评分，输出行序与原 CSV 对齐。
    saved = torch.load(path, map_location="cpu", weights_only=True)
    folder = data_root / saved.get("source", saved["dataset"]) / str(saved["fold"])
    hashes = split_hashes(folder, saved["test_splits"])
    # 先核验全部测试文件，避免较晚的划分核验失败时留下前一划分的输出。
    hash_file = path.parent / "split_hashes.json"
    if hash_file.is_file():
        expected = json.loads(hash_file.read_text(encoding="utf-8"))
        for split, digest in hashes.items():
            if digest != expected.get(split):
                raise ValueError(f"{folder / (split + '.csv')} 的 SHA-256 与 {hash_file} 记录不符。")
    model_args = saved["model_args"]
    labels = saved.get("labels")
    model = MolBridge(**model_args)
    records, cache = prepare_splits(data_root, folder, saved["test_splits"], model_args["num_classes"],
                                    labels=labels)
    model.load_state_dict(saved["weights"])
    model.to(device)
    if output_dir is None:
        output_dir = Path(mkdtemp(prefix="eval-", dir=path.resolve().parent))
    results = {}
    for split, rows in records.items():
        loader = make_loader(rows, cache, saved)
        results[split], predictions, probabilities = evaluate(model, loader, device, collect_probabilities=True)
        write_predictions(output_dir / f"{split}_predictions.csv", loader.dataset.records, predictions, probabilities)
    report = {"epoch": saved["epoch"], "scores": results, "split_sha256": hashes}
    if labels is not None:
        report["labels"] = labels
    write_json(output_dir / "metrics.json", report)
    print(f"评估目录 {output_dir}\n{results}", flush=True)
    return results


def train_fold(config, dataset, fold, data_root, directory, device):
    spec = config["datasets"][dataset]
    settings = config["training"]
    structure_weight = settings.get("structure_weight", 0.0)
    model_args = {**config["model"], "num_classes": spec["num_classes"],
                  "structure_supervision": structure_weight > 0}
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    source = spec.get("source", dataset)
    labels = spec.get("labels")
    folder = data_root / source / str(fold)
    records, cache = prepare_splits(data_root, folder, ("train", "val"), spec["num_classes"],
                                    labels=labels)
    train_loader = make_loader(records["train"], cache, settings, shuffle=True, with_structure=structure_weight > 0)
    valid_loader = make_loader(records["val"], cache, settings)
    model = MolBridge(**model_args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    best_f1, best_epoch = -1.0, 0
    directory.mkdir()
    hashes = split_hashes(folder, ["train", "val", *spec["test_splits"]])
    write_json(directory / "split_hashes.json", hashes)
    with (directory / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "lr", "train_loss", "val_loss", "val_accuracy", "val_macro_f1",
                         "train_ddi_loss", "train_structure_loss"])
        for epoch in range(1, settings["epochs"] + 1):
            lr = learning_rate(epoch, peak_lr=settings["lr"], epochs=settings["epochs"],
                               warmup_epochs=settings["warmup_epochs"])
            for group in optimizer.param_groups:
                group["lr"] = lr
            loss, ddi, auxiliary = train_epoch(model, train_loader, optimizer, device,
                                               clip_norm=settings["clip_norm"], structure_weight=structure_weight)
            metrics, _, _ = evaluate(model, valid_loader, device)
            if not all(math.isfinite(value) for value in [loss, *metrics.values()]):
                raise FloatingPointError("训练或验证指标出现非有限值。")
            score = metrics["macro_f1"]
            writer.writerow([epoch, lr, loss, metrics["loss"], metrics["accuracy"], score, ddi, auxiliary])
            stream.flush()
            print(f"fold={fold} epoch={epoch} lr={lr:.6g} train_loss={loss:.4f} val_macro_f1={score:.4f}", flush=True)
            if score > best_f1:
                best_f1, best_epoch = score, epoch
                saved = {
                    "weights": model.state_dict(), "model_args": model_args, "epoch": epoch,
                    "val_macro_f1": score, "dataset": dataset, "fold": fold,
                    "source": source, "labels": labels,
                    "test_splits": spec["test_splits"], "batch_size": settings["batch_size"],
                    "num_workers": settings["num_workers"],
                }
                temporary = directory / "best.tmp"
                torch.save(saved, temporary)
                temporary.replace(directory / "best.pt")
            if settings["patience"] and epoch - best_epoch >= settings["patience"]:
                break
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


def train(config, dataset, folds, data_root, output_root, device):
    settings = config["training"]
    if settings["epochs"] < 1 or settings["batch_size"] < 1 or settings["patience"] < 0:
        raise ValueError("epochs 和 batch_size 必须为正数，patience 必须为非负数。")
    if not 0 <= settings["warmup_epochs"] < settings["epochs"]:
        raise ValueError("warmup_epochs 必须非负且小于 epochs。")
    structure_weight = settings.get("structure_weight", 0.0)
    if not math.isfinite(structure_weight) or structure_weight < 0:
        raise ValueError("structure_weight 必须为有限非负数。")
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
    results = {}
    for fold in folds:
        results[fold] = train_fold(config, dataset, fold, data_root, directory / f"fold-{fold}", device)
    means = {split: {} for split in results[folds[0]]}
    for split, metrics in results[folds[0]].items():
        for metric in metrics:
            scores = [row[split][metric] for row in results.values() if row[split][metric] is not None]
            means[split][metric] = mean(scores) if scores else None
    write_json(directory / "summary.json", {"folds": results, "mean": means})
