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

from .cartesian import CartesianMolBridge
from .data import make_loader, prepare_molecule_cache, read_pairs
from .metrics import classification_metrics, ranking_metrics, write_predictions
from .model import MolBridge


def build_model(*, architecture="molbridge", **kwargs):
    """训练和重评从同一份参数构建模型，旧配置默认使用原子图。"""
    if architecture == "cartesian":
        return CartesianMolBridge(**kwargs)
    if architecture == "molbridge":
        return MolBridge(**kwargs)
    raise ValueError(f"未知模型架构 {architecture}")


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


def train_epoch(model, loader, optimizer, device, *, clip_norm, max_pair_nodes=None):
    model.train()
    total_loss = 0.0
    for pairs, labels in loader:
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        start = 0
        for chunk in pairs.chunks(max_pair_nodes):
            end = start + len(chunk.split)
            loss = batch_loss(model(chunk.to(device)), labels[start:end])
            # 每个药对等权。小块反传后立即释放激活，整批只裁剪和更新一次。
            (loss * ((end - start) / len(labels))).backward()
            total_loss += loss.item() * (end - start)
            start = end
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm, error_if_nonfinite=True)
        optimizer.step()
    return total_loss / len(loader.dataset)


@torch.inference_mode()
def evaluate(model, loader, device, *, collect_probabilities=False, max_pair_nodes=None):
    model.eval()
    predictions, labels = [], []
    probability_batches = []
    total_loss = 0.0
    for pairs, target in loader:
        target = target.to(device)
        scores = torch.cat([model(chunk.to(device)) for chunk in pairs.chunks(max_pair_nodes)])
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


def prepare_splits(data_root, folder, splits, num_classes):
    records = {split: read_pairs(folder / f"{split}.csv", num_classes) for split in splits}
    smiles = (smiles for rows in records.values() for first, second, _ in rows for smiles in (first, second))
    return records, prepare_molecule_cache(data_root, smiles)


def evaluate_checkpoint(path, data_root, device, *, output_dir=None):
    # 同一个入口用于训练结束时测试和日后重新评分，输出行序与原 CSV 对齐。
    saved = torch.load(path, map_location="cpu", weights_only=True)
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
    model = build_model(**saved["model_args"])
    model.load_state_dict(saved["weights"])
    model.to(device)
    if output_dir is None:
        output_dir = Path(mkdtemp(prefix="eval-", dir=path.resolve().parent))
    results = {}
    for split, rows in records.items():
        loader = make_loader(rows, cache, saved)
        results[split], predictions, probabilities = evaluate(
            model, loader, device, collect_probabilities=True, max_pair_nodes=saved.get("max_pair_nodes")
        )
        write_predictions(output_dir / f"{split}_predictions.csv", loader.dataset.records, predictions, probabilities)
    write_json(output_dir / "metrics.json", {"epoch": saved["epoch"], "scores": results, "split_sha256": hashes})
    print(f"评估目录 {output_dir}\n{results}", flush=True)
    return results


def train_fold(config, dataset, fold, data_root, directory, device):
    spec = config["datasets"][dataset]
    settings = config["training"]
    model_args = {**config["model"], "num_classes": spec["num_classes"]}
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    folder = data_root / dataset / str(fold)
    records, cache = prepare_splits(data_root, folder, ("train", "val"), spec["num_classes"])
    train_loader = make_loader(records["train"], cache, settings, shuffle=True)
    valid_loader = make_loader(records["val"], cache, settings)
    model = build_model(**model_args).to(device)
    max_pair_nodes = settings.get("max_pair_nodes")
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    best_f1, best_epoch = -1.0, 0
    directory.mkdir()
    hashes = split_hashes(folder, ["train", "val", *spec["test_splits"]])
    write_json(directory / "split_hashes.json", hashes)
    with (directory / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "lr", "train_loss", "val_loss", "val_accuracy", "val_macro_f1"])
        for epoch in range(1, settings["epochs"] + 1):
            lr = learning_rate(epoch, peak_lr=settings["lr"], epochs=settings["epochs"],
                               warmup_epochs=settings["warmup_epochs"])
            for group in optimizer.param_groups:
                group["lr"] = lr
            loss = train_epoch(model, train_loader, optimizer, device, clip_norm=settings["clip_norm"],
                               max_pair_nodes=max_pair_nodes)
            metrics, _, _ = evaluate(model, valid_loader, device, max_pair_nodes=max_pair_nodes)
            if not all(math.isfinite(value) for value in [loss, *metrics.values()]):
                raise FloatingPointError("训练或验证指标出现非有限值。")
            score = metrics["macro_f1"]
            writer.writerow([epoch, lr, loss, metrics["loss"], metrics["accuracy"], score])
            stream.flush()
            print(f"fold={fold} epoch={epoch} lr={lr:.6g} train_loss={loss:.4f} val_macro_f1={score:.4f}", flush=True)
            if score > best_f1:
                best_f1, best_epoch = score, epoch
                saved = {
                    "weights": model.state_dict(), "model_args": model_args, "epoch": epoch,
                    "val_macro_f1": score, "dataset": dataset, "fold": fold,
                    "test_splits": spec["test_splits"], "batch_size": settings["batch_size"],
                    "num_workers": settings["num_workers"],
                    "max_pair_nodes": max_pair_nodes,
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
    limit = settings.get("max_pair_nodes")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("max_pair_nodes 必须为正整数或 null。")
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
    results = {}
    for fold in folds:
        results[fold] = train_fold(config, dataset, fold, data_root, directory / f"fold-{fold}", device)
    means = {split: {} for split in results[folds[0]]}
    for split, metrics in results[folds[0]].items():
        for metric in metrics:
            scores = [row[split][metric] for row in results.values() if row[split][metric] is not None]
            means[split][metric] = mean(scores) if scores else None
    write_json(directory / "summary.json", {"folds": results, "mean": means})
