"""DDI 事件预测指标和逐药对输出。"""

import csv

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def classification_metrics(labels, predictions):
    # 沿用历史口径，宏平均覆盖真实值或预测值出现过的类别。
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
    }


def ranking_metrics(labels, probabilities):
    """每个实际出现的类别做一对其余比较，再等权平均。"""
    labels = np.asarray(labels)
    classes = np.unique(labels)
    if len(classes) < 2:
        return {"macro_auroc": None, "macro_aupr": None}
    targets = labels[:, None] == classes
    scores = probabilities[:, classes]
    return {
        "macro_auroc": float(roc_auc_score(targets, scores, average="macro")),
        "macro_aupr": float(average_precision_score(targets, scores, average="macro")),
    }


def write_predictions(path, records, predictions, probabilities):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        columns = [f"prob_{label}" for label in range(probabilities.shape[1])]
        writer.writerow(["smile_1", "smile_2", "label", "prediction", *columns])
        for pair, prediction, scores in zip(records, predictions, probabilities.tolist(), strict=True):
            writer.writerow([*pair, prediction, *scores])
