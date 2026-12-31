"""单次训练只保留最小 Meta CE 权重。学习率搜索在相同划分和初始化上比较。"""

import csv
import math
import sys
from datetime import datetime
from time import perf_counter

import torch
import yaml
from torch.nn import functional as F

from ..stages import sha256
from ..train import code_revision, learning_rate, update_weights, write_json
from .metrics import meta_ce, report, smooth_targets
from .model import PatternReward, load_reward


class Batches:
    """常驻设备的指纹表、模式下标和监督。仅按批次生成配对输入。"""

    def __init__(self, data, device, *, training):
        self.fps = torch.from_numpy(data.fingerprints).to(device)
        self.meta = torch.from_numpy(data.meta).to(device)
        self.meta_counts = torch.from_numpy(data.meta_counts).to(device)
        if training:
            self.train = torch.from_numpy(data.train).to(device)
            prior = torch.as_tensor(data.prior, device=device, dtype=torch.float32)
            counts = torch.as_tensor(data.train_counts, device=device, dtype=torch.float32)
            self.targets = smooth_targets(counts, prior)

    def train_epoch(self, model, optimizer, batch_size, clip_norm):
        model.train()
        order = torch.randperm(len(self.train), device=self.fps.device)
        total = self.fps.new_zeros(())
        for batch in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = model(self.fps[self.train[batch]])
            loss = F.cross_entropy(logits, self.targets[batch])
            update_weights(model, optimizer, loss, clip_norm)
            total += loss.detach() * len(batch)
        return total.item() / len(order)

    @torch.inference_mode()
    def predict(self, model, batch_size):
        model.eval()
        return torch.cat([model(self.fps[idx]).log_softmax(1) for idx in self.meta.split(batch_size)])


def fit(batches, info, config, output):
    settings = config["training"]
    lr = settings["lr"]
    epochs, warmup = settings["epochs"], settings["warmup_epochs"]
    if epochs < 1 or not 0 <= warmup < epochs or settings["batch_size"] < 1:
        raise ValueError("需要正的 batch_size 和 0 ≤ warmup_epochs < epochs")
    if not math.isfinite(lr) or lr <= 0 or settings["clip_norm"] <= 0:
        raise ValueError("学习率和梯度裁剪阈值应为正数")

    output.mkdir()
    (output / "config.yml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    device = batches.fps.device
    run = {
        "data": info, "code": code_revision(), "command": sys.argv,
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "started": datetime.now().astimezone().isoformat(), "status": "running",
    }
    write_json(output / "run.json", run)
    torch.manual_seed(settings["seed"])
    model = PatternReward(**config["model"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=settings["weight_decay"])
    best_ce = math.inf
    path = output / "best.pt"
    with (output / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "lr", "train_ce", "meta_ce", "seconds"])
        for epoch in range(1, epochs + 1):
            start = perf_counter()
            rate = learning_rate(epoch, peak_lr=lr, epochs=epochs, warmup_epochs=warmup)
            for group in optimizer.param_groups:
                group["lr"] = rate
            loss = batches.train_epoch(model, optimizer, settings["batch_size"], settings["clip_norm"])
            logp = batches.predict(model, settings["batch_size"])
            ce = meta_ce(logp, batches.meta_counts).item()
            if not math.isfinite(ce):
                raise FloatingPointError(f"第 {epoch} 轮 Meta CE 非有限")
            if ce < best_ce:
                best_ce = ce
                torch.save({"config": config, "source": info["source"], "model": model.state_dict(),
                            "epoch": epoch, "meta_ce": ce}, output / "best.tmp")
                (output / "best.tmp").replace(path)
            seconds = perf_counter() - start
            writer.writerow([epoch, rate, loss, ce, seconds])
            stream.flush()
            print(f"lr={lr} epoch={epoch}/{epochs} train_ce={loss:.6f} "
                  f"meta_ce={ce:.6f} best={best_ce:.6f} {seconds:.2f}s", flush=True)
    run.update(status="completed", finished=datetime.now().astimezone().isoformat(),
               best_sha256=sha256(path), best_ce=best_ce)
    write_json(output / "run.json", run)
    return path


def select(data, batches, paths, output):
    """从各组最优权重按原始 Meta CE 选出一组，再从磁盘重评并与基线比较。"""
    candidates = []
    best = None
    for path in paths:
        model, state = load_reward(path, batches.fps.device, source=data.info["source"])
        settings = state["config"]["training"]
        candidate = {"checkpoint": str(path.resolve()), "epoch": state["epoch"],
                     "lr": settings["lr"], "meta_ce": state["meta_ce"]}
        if best is None or candidate["meta_ce"] < best["meta_ce"]:
            best = candidate
            best_model, batch_size = model, settings["batch_size"]
        candidates.append(candidate)
    logp = batches.predict(best_model, batch_size)
    results = report(data, logp)
    selection = {"best": best, "candidates": candidates}
    write_json(output / "selection.json", selection)
    write_json(output / "metrics.json", results)
    print("最佳权重", best, flush=True)
    print("Meta", results["all"], flush=True)
    return selection
