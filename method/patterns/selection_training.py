"""INV-005/OPT-002。冻结奖励模型，用原始 Train（含 Meta）训练选择策略。"""

import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

import torch
import yaml

from ..data import read_pairs
from ..metrics import classification_metrics, score_predictions, write_predictions
from ..stages import sha256
from ..train import code_revision, write_json
from . import double_dqn, full_q
from .data import CLASSES, reward_split
from .model import load_reward
from .rollout import accumulate, greedy_order, prefix_scores
from .selection import Candidates, Molecule, PatternPolicy


class SelectionTask:
    def __init__(self, config):
        self.device = torch.device(config["device"])
        self.double_dqn = config.get("algorithm") == "double_dqn"
        self.full_q = config.get("algorithm") == "full_q"
        self.block_size = config["training"].get("block_size")
        self.max_patterns = config["training"].get("max_patterns")
        root = Path(config["data_root"])
        self.folder = root / "Deng" / "0"
        self.records, train, meta, source = reward_split(root)
        checkpoint = Path(config["reward_checkpoint"])
        digest = sha256(checkpoint)
        if digest != config["reward_sha256"]:
            raise ValueError("奖励模型 SHA-256 与配置不符")
        self.reward, state = load_reward(checkpoint, self.device, source=source)
        if state["epoch"] != 6:
            raise ValueError("需要 OPT-001/1 的第 6 轮权重")
        labels = torch.tensor([self.records[i].label for i in train])
        prior = torch.bincount(labels, minlength=CLASSES).double() / len(train)
        self.log_prior = prior.log().to(self.device)
        self.source = dict(source, reward_sha256=digest, reward_epoch=state["epoch"],
                           train=len(train), meta=len(meta), policy_train=len(self.records),
                           prior=prior.tolist())
        self.molecules = {}

    def candidates(self, record):
        a, b, _ = record
        for smiles in (a, b):
            if smiles not in self.molecules:
                self.molecules[smiles] = Molecule(smiles, self.device)
        return Candidates(self.molecules[a], self.molecules[b])

    def train_epoch(self, policy, optimizer, settings):
        policy.train()
        size = len(self.records)
        total = self.log_prior.new_zeros(())
        selections = stopped = 0
        for batch in torch.randperm(size).split(settings["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            for i in batch.tolist():
                row = self.records[i]
                gain, count = accumulate(policy, self.reward, self.candidates(row), self.log_prior,
                                         row.label, settings["cost"], len(batch), samples=settings["samples"])
                total += gain
                selections += count
                stopped += count == 0
            if not torch.isfinite(total):
                raise FloatingPointError("策略累计回报非有限")
            optimizer.step()
        return {"train_return": total.item() / size, "train_mean_count": selections / size,
                "train_empty_rate": stopped / size}

    @torch.no_grad()
    def evaluate(self, policy, records, output=None):
        policy.eval()
        scores, first, lengths = [], [], []
        choices = []
        prefix_count = 3 if output is not None and self.double_dqn else 1
        for row in records:
            pair = self.candidates(row)
            if self.full_q:
                order = full_q.greedy_order(policy, pair, self.block_size)
            else:
                order = greedy_order(policy, pair, max_patterns=self.max_patterns)
            prefixes, logits = prefix_scores(pair, self.reward, self.log_prior, order,
                                             prefix_count=prefix_count)
            scores.append(logits)
            first.append(prefixes[0] if order else -1)
            lengths.append(len(order))
            if output is not None:
                choices.append((order, prefixes))
        labels = torch.tensor([row.label for row in records])
        metrics, predictions, probs = score_predictions(
            torch.stack(scores).cpu(), labels, collect_probabilities=True
        )
        metrics.update(selection_metrics(labels, torch.tensor(predictions), torch.tensor(first),
                                         torch.tensor(lengths)))
        if output is not None:
            write_predictions(output / "predictions.csv", records, predictions, probs)
            if self.double_dqn:
                write_prefix_metrics(output, labels, predictions, choices)
            with (output / "patterns.jsonl").open("w", encoding="utf-8") as stream:
                for row, (order, prefixes), pred in zip(records, choices, predictions, strict=True):
                    pair = self.candidates(row)
                    example = {
                        "smile_1": row.smile_1, "smile_2": row.smile_2,
                        "first_prediction": prefixes[0] if order else None, "prediction": pred,
                        "patterns": [pair.describe(i) for i in order],
                    }
                    if self.double_dqn:
                        example["prefix_predictions"] = prefixes
                    if self.full_q:
                        example["candidate_count"] = pair.size
                    stream.write(json.dumps(example) + "\n")
        return metrics


def write_prefix_metrics(output, labels, predictions, choices):
    """比较保留前 k 条与执行完整策略，提前停止（含空集）时沿用最终预测。"""
    full_hit = torch.tensor(predictions) == labels
    report = {}
    for k in (1, 2, 3):
        truncated = [prefixes[k - 1] if len(order) > k else pred
                     for (order, prefixes), pred in zip(choices, predictions, strict=True)]
        hit = torch.tensor(truncated) == labels
        report[str(k)] = {
            **classification_metrics(labels.tolist(), truncated),
            "pairs": len(labels),
            "mean_count": sum(min(k, len(order)) for order, _ in choices) / len(labels),
            "corrected_by_full": (~hit & full_hit).sum().item(),
            "regressed_by_full": (hit & ~full_hit).sum().item(),
        }
    write_json(output / "prefix_metrics.json", report)


def selection_metrics(labels, predictions, first, lengths):
    hit = predictions == labels
    first_hit = first == labels
    used = lengths > 0

    def mean(values):
        return values.double().mean().item() if len(values) else None

    return {
        "pairs": len(labels), "mean_count": mean(lengths),
        "empty_count": (~used).sum().item(), "empty_rate": mean(~used),
        "empty_accuracy": mean(hit[~used]), "nonempty_accuracy": mean(hit[used]),
        "first_accuracy": mean(first_hit[used]),
        "corrected": (used & ~first_hit & hit).sum().item(),
        "regressed": (used & first_hit & ~hit).sum().item(),
        "one_rate": mean(lengths == 1), "two_rate": mean(lengths == 2),
        "three_rate": mean(lengths == 3), "four_plus_rate": mean(lengths >= 4),
    }


def fit(task, policy, config, val, output):
    settings = config["training"]
    optimizer = torch.optim.Adam(policy.parameters(), lr=settings["lr"])
    trainer = None
    if config.get("algorithm") == "double_dqn":
        trainer = double_dqn.DoubleDQN(task, policy, optimizer, settings)
    elif config.get("algorithm") == "full_q":
        trainer = full_q.FullQ(task, policy, optimizer, settings)
    best = -1
    writer = None
    checkpoint = output / "best.pt"
    with (output / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        for epoch in range(1, settings["epochs"] + 1):
            start = perf_counter()
            if trainer is None:
                train = task.train_epoch(policy, optimizer, settings)
            else:
                train = trainer.train_epoch(epoch)
            metrics = task.evaluate(policy, val)
            if not math.isfinite(metrics["loss"]):
                raise FloatingPointError("验证集交叉熵非有限")
            if metrics["accuracy"] > best:
                best = metrics["accuracy"]
                torch.save({"model": policy.state_dict(), "source": task.source,
                            "config": config, "epoch": epoch, "val": metrics}, output / "best.tmp")
                (output / "best.tmp").replace(checkpoint)
            row = {"epoch": epoch, **train, **{f"val_{k}": v for k, v in metrics.items()},
                   "seconds": perf_counter() - start}
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(f"epoch={epoch} return={train['train_return']:.5f} val_acc={metrics['accuracy']:.5f} "
                  f"empty={metrics['empty_rate']:.3%} best={best:.5f} {row['seconds']:.2f}s", flush=True)
    return checkpoint


def run(config, output, *, evaluate=None, split="val"):
    if split not in ("val", "test") or (split == "test" and not evaluate):
        raise ValueError("Test 只能显式加载已选权重进行评价")
    settings = config["training"]
    if type(config["normalize_candidates"]) is not bool:
        raise ValueError("normalize_candidates 必须是布尔值")
    algorithm = config.get("algorithm", "policy_gradient")
    if algorithm not in ("policy_gradient", "double_dqn", "full_q"):
        raise ValueError("未知的选择算法")
    if algorithm != "policy_gradient" and config["normalize_candidates"]:
        raise ValueError("Q 值直接估计累计回报，不支持候选数校正")
    if algorithm == "policy_gradient" and settings.get("max_patterns") is not None:
        raise ValueError("max_patterns 只适用于 Q 网络")
    if algorithm == "full_q":
        full_q.validate(settings)
    trained_limit = settings.get("max_patterns")
    if evaluate is not None:
        state = torch.load(evaluate, map_location="cpu", weights_only=True)
        if state["config"].get("algorithm", "policy_gradient") != algorithm:
            raise ValueError("不能跨选择算法加载策略权重")
    if evaluate is not None and algorithm == "double_dqn":
        # 旧版 /2 权重没有该字段。重评可以截短路径，不能越过训练时的终点。
        trained_limit = state["config"]["training"].get("max_patterns")
        limit = settings.get("max_patterns")
        double_dqn.validate_limit(trained_limit)
        double_dqn.validate_limit(limit)
        if limit is None:
            config = dict(config, training=dict(settings, max_patterns=trained_limit))
        elif trained_limit is not None and limit > trained_limit:
            raise ValueError("重评上限不能超过训练时的 max_patterns")
    if not evaluate:
        for key in ("batch_size", "epochs"):
            if type(settings[key]) is not int or settings[key] < 1:
                raise ValueError(f"训练需指定正整数 {key}")
        if algorithm == "double_dqn":
            double_dqn.validate(settings)
        elif algorithm == "policy_gradient":
            samples = settings["samples"]
            if samples is not None and (type(samples) is not int or samples < 2):
                raise ValueError("samples 需为至少 2 的整数，或 null 表示全枚举")
        lr = settings["lr"]
        if not lr or not math.isfinite(lr) or lr < 0:
            raise ValueError("训练需指定正学习率 lr")
        if not math.isfinite(settings["cost"]) or settings["cost"] < 0:
            raise ValueError("cost 应为非负数")
    torch.manual_seed(settings["seed"])
    task = SelectionTask(config)
    policy = PatternPolicy(normalize_candidates=config["normalize_candidates"]).to(task.device)
    path = task.folder / f"{split}.csv"
    records = read_pairs(path, CLASSES)
    provenance = {
        "source": task.source, "code": code_revision(), "command": sys.argv,
        "split": split, "split_sha256": sha256(path), "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "evaluation_only": evaluate is not None,
        "hardware": torch.cuda.get_device_name(task.device) if task.device.type == "cuda" else str(task.device),
        "started": datetime.now().astimezone().isoformat(), "status": "running",
    }
    if algorithm in ("double_dqn", "full_q"):
        provenance["trained_max_patterns"] = trained_limit
        provenance["max_patterns"] = task.max_patterns
    (output / "config.yml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    write_json(output / "run.json", provenance)
    try:
        best = evaluate
        if best is None:
            best = fit(task, policy, config, records, output)
            state = torch.load(best, map_location="cpu", weights_only=True)
        if state["source"] != task.source:
            raise ValueError("策略权重的数据或奖励模型与当前配置不一致")
        if state["config"]["normalize_candidates"] != policy.normalize_candidates:
            raise ValueError("重评必须沿用训练时的候选得分校正设置，请加载对应 config.yml")
        policy.load_state_dict(state["model"])
        metrics = task.evaluate(policy, records, output)
        write_json(output / "metrics.json", metrics)
        if algorithm == "full_q" and not evaluate:
            write_json(output / "train_metrics.json", task.evaluate(policy, task.records))
        provenance.update(status="completed", best_epoch=state["epoch"], best_sha256=sha256(best),
                          checkpoint=str(best.resolve()), val_accuracy=state["val"]["accuracy"])
        return metrics
    finally:
        if provenance["status"] == "running":
            provenance["status"] = "interrupted"
        provenance["finished"] = datetime.now().astimezone().isoformat()
        write_json(output / "run.json", provenance)
