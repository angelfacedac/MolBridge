"""以 Meta 原始命中次数计算交叉熵，按 Train 支持度、纯度和药物重叠分组。"""

import torch


def smooth_targets(counts, prior):
    """方案 B。一条模式一个软标签，先验按 Train 药对计算。"""
    n = counts.sum(1, keepdim=True)
    d = (counts - n * prior).amax(1, keepdim=True).clamp_min(0)
    return (d * (counts / n) + prior) / (1 + d)


def meta_ce(logp, counts):
    """以每次模式命中为单位。选模与最终报告使用同一个计算。"""
    return -(counts * logp).sum(dtype=torch.float64) / counts.sum()


def metrics(logp, counts):
    support = counts.sum(1)
    if not len(support):
        return {"patterns": 0, "hits": 0, "ce": None, "pattern_ce": None,
                "accuracy": None, "macro_f1": None}
    predicted = logp.argmax(1)
    # 每条模式的预测相同，用频数直接构造混淆矩阵，避免重复展开命中。
    matrix = counts.new_zeros((counts.size(1), counts.size(1)))
    matrix.index_add_(0, predicted, counts)
    denominator = matrix.sum(0) + matrix.sum(1)
    include = denominator > 0
    f1 = 2 * matrix.diag()[include].double() / denominator[include]
    return {
        "patterns": len(counts), "hits": int(support.sum()),
        "ce": meta_ce(logp, counts).item(),
        "pattern_ce": float((-(counts * logp).sum(1) / support).mean()),
        "accuracy": float(matrix.diag().sum().double() / support.sum()), "macro_f1": f1.mean().item(),
    }


def report(data, model_logp=None):
    """主指标与分组对比均按 Meta 自身的命中计数，不平滑 Meta。"""
    index = torch.from_numpy(data.train_index)
    seen = index >= 0
    singleton = torch.from_numpy(data.singleton)
    counts = torch.from_numpy(data.meta_counts)
    prior = torch.from_numpy(data.prior)
    lookup = prior.expand_as(counts).clone()
    train = torch.from_numpy(data.train_counts)
    matched = train[index[seen]]
    lookup[seen] = smooth_targets(matched.double(), prior)
    predictions = {"prior": prior.log().expand_as(counts), "lookup": lookup.log()}
    if model_logp is not None:
        predictions["model"] = model_logp.cpu()

    support = torch.zeros_like(index)
    maximum = torch.zeros_like(index)
    support[seen] = matched.sum(1)
    maximum[seen] = matched.amax(1).long()
    pure = seen & (maximum == support)
    groups = {
        "all": slice(None), "seen": seen, "outside": ~seen,
        "singleton": singleton, "unseen": ~seen & ~singleton,
        "purity_ge_90": seen & (10 * maximum >= 9 * support),
        "pure": pure, "pure_2_9": pure & (support < 10), "pure_ge_10": pure & (support >= 10),
    }
    results = {}
    for group, mask in groups.items():
        results[group] = {key: metrics(logp[mask], counts[mask]) for key, logp in predictions.items()}

    # 支持度门槛在过滤药物前应用。保留过滤后仅剩一次命中的模式。
    disjoint = torch.from_numpy(data.disjoint_counts)
    mask = disjoint.sum(1) > 0
    results["disjoint"] = {key: metrics(logp[mask], disjoint[mask]) for key, logp in predictions.items()}
    return results
