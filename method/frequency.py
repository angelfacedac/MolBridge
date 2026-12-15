"""INV-003/OPT-003/1：用两种药各自的历史事件频率预测药对事件。"""

from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev
from tempfile import mkdtemp

import numpy as np
import yaml

from .data import read_pairs
from .metrics import classification_metrics, ranking_metrics, write_predictions
from .train import code_revision, split_hashes, write_json


class EventFrequencies:
    """只统计本折训练记录，药物出现在任意一侧都计入同一张表。"""

    def __init__(self, train, num_classes):
        self.global_counts = np.zeros(num_classes, dtype=np.int64)
        self.counts = defaultdict(lambda: np.zeros(num_classes, dtype=np.int64))
        for left, right, label in train:
            self.global_counts[label] += 1
            for drug in {left, right}:
                self.counts[drug][label] += 1

    def predict(self, left, right):
        """返回预测类别、归一化分数和选用的规则。预测只接收两个药物标识。"""
        a, b = self.counts.get(left), self.counts.get(right)
        if a is None and b is None:
            scores, rule = self.global_counts, "both_unseen"
        elif a is None or b is None:
            scores, rule = (a if a is not None else b), "one_unseen"
        else:
            # 各类的分母 n_A * n_B 相同，保留整数到最后一步，避免浮点误差打破并列。
            scores, rule = a * b, "product"
            if not scores.any():
                # 无共同类别时，两个频率向量等权平均，药物出现次数不同也各占一半。
                scores, rule = a * b.sum() + b * a.sum(), "disjoint"

        # 同分优先选训练集中更常见的类别，再按类别编号从小到大选择。
        tied = np.flatnonzero(scores == scores.max())
        prediction = tied[self.global_counts[tied].argmax()]
        return int(prediction), scores / scores.sum(), rule


def evaluate_fold(folder, output, num_classes):
    hashes = split_hashes(folder, ["train", "test"])
    model = EventFrequencies(read_pairs(folder / "train.csv", num_classes), num_classes)
    test = read_pairs(folder / "test.csv", num_classes)
    predictions, rules = [], Counter()
    probabilities = np.empty((len(test), num_classes))
    for i, row in enumerate(test):
        prediction, probabilities[i], rule = model.predict(row.smile_1, row.smile_2)
        predictions.append(prediction)
        rules[rule] += 1
    labels = [row.label for row in test]
    scores = classification_metrics(labels, predictions)
    scores.update(ranking_metrics(labels, probabilities))

    output.mkdir()
    write_predictions(output / "test_predictions.csv", test, predictions, probabilities)
    write_json(output / "split_hashes.json", hashes)
    write_json(output / "metrics.json", {
        "scores": {"test": scores}, "rule_counts": rules, "split_sha256": hashes,
    })
    return scores


def run_frequency(config, dataset, folds, data_root, output_root):
    """每折独立计数和评估，无需验证集、梯度更新或模型权重。"""
    output_root.mkdir(parents=True, exist_ok=True)
    prefix = f"INV-003-OPT-003-1-{dataset}-{datetime.now():%Y%m%d-%H%M%S}-"
    directory = Path(mkdtemp(prefix=prefix, dir=output_root))
    print(f"评估目录 {directory}", flush=True)
    effective = deepcopy(config)
    effective.update(dataset=dataset, device="cpu", data_root=str(data_root), output_root=str(output_root))
    effective["datasets"][dataset]["folds"] = list(folds)
    (directory / "config.yml").write_text(
        yaml.safe_dump(effective, allow_unicode=True, sort_keys=False), encoding="utf-8",
    )
    write_json(directory / "run.json", {"config": effective, "code": code_revision()})

    results = {}
    for fold in folds:
        scores = evaluate_fold(data_root / dataset / str(fold), directory / f"fold-{fold}",
                               config["datasets"][dataset]["num_classes"])
        results[fold] = {"test": scores}
        print(f"fold={fold} ACC={scores['accuracy']:.2%} Macro-F1={scores['macro_f1']:.2%}", flush=True)

    means, stds = {}, {}
    for metric in results[folds[0]]["test"]:
        values = [row["test"][metric] for row in results.values() if row["test"][metric] is not None]
        means[metric] = mean(values) if values else None
        stds[metric] = stdev(values) if len(values) > 1 else None
    write_json(directory / "summary.json", {"folds": results, "mean": {"test": means}, "std": {"test": stds}})
    print(f"平均 ACC={means['accuracy']:.2%} Macro-F1={means['macro_f1']:.2%}")
