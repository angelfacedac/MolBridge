"""OPT-004/10：只用训练药对优化奖励预测器的药物分组。"""

from itertools import combinations

import numpy as np


def _score(missing, masked_sides, totals, sizes):
    """按顺序最小化缺类数、双侧无效药对数、无效侧数、训练样本极差。"""
    # 只要某个预测器缺某类，该类每条训练记录就至少有一侧属于它的留出组。
    # 因此无效侧数减去受影响的药对数，恰好是双侧都无效的药对数。
    affected = ((missing > 0) * totals).sum(axis=-1)
    return missing.sum(axis=-1), masked_sides - affected, masked_sides, np.ptp(sizes, axis=-1)


def _group_counts(groups, count, left, right, labels, degree):
    # kept[k, c] 是排除第 k 组后，预测器还剩多少条 c 类训练药对。
    kept = np.zeros((count, degree.shape[1]), dtype=np.int32)
    # links[k, i, c] 是药物 i 与组 k 以外的药物组成的 c 类药对数。
    links = np.zeros((count, *degree.shape), dtype=np.int32)
    same = left == right
    for k in range(count):
        a, b = groups[left] != k, groups[right] != k
        kept[k] = np.bincount(labels[a & b], minlength=degree.shape[1])
        # 自身配对随该药物一起加入或移出，只算一条记录。
        first, second = b | same, a & ~same
        np.add.at(links[k], (left[first], labels[first]), 1)
        np.add.at(links[k], (right[second], labels[second]), 1)
    return kept, links


def _best_swap(groups, count, left, right, labels, degree):
    """枚举跨组交换。每次只需重算两个预测器，行和列分别对应两组的药物。"""
    members = [np.flatnonzero(groups == k) for k in range(count)]
    position = np.empty_like(groups)
    for drugs in members:
        position[drugs] = np.arange(len(drugs))

    totals = np.bincount(labels)
    kept, links = _group_counts(groups, count, left, right, labels, degree)
    sizes = kept.sum(axis=1)
    endpoints = np.stack([degree[drugs].sum(axis=0, dtype=np.int32) for drugs in members])
    missing = kept == 0
    masked = (missing * endpoints).sum(axis=1)
    best = _score(missing.sum(axis=0), masked.sum(), totals, sizes)
    swap = None
    for g, h in combinations(range(count), 2):
        x, y = members[g], members[h]
        # 交换 i、j 后，(i,j) 仍被两个预测器排除，不能算作新加入的药对。
        forward = (groups[left] == g) & (groups[right] == h)
        reverse = (groups[left] == h) & (groups[right] == g)
        i = position[np.r_[left[forward], right[reverse]]]
        j = position[np.r_[right[forward], left[reverse]]]
        shared = np.r_[labels[forward], labels[reverse]]

        # g 恢复 i 并排除 j，h 恢复 j 并排除 i。同一对药物可以有多条记录。
        new_g = kept[g] + links[g, x, None] - links[g, y]
        new_h = kept[h] + links[h, y] - links[h, x, None]
        np.add.at(new_g, (i, j, shared), -1)
        np.add.at(new_h, (i, j, shared), -1)
        gap_g, gap_h = new_g == 0, new_h == 0
        other = [k for k in range(count) if k not in (g, h)]
        gaps = missing[other].sum(axis=0) + gap_g + gap_h
        delta = degree[y] - degree[x, None]
        sides = masked[other].sum() + (gap_g * (endpoints[g] + delta)).sum(axis=-1)
        sides += (gap_h * (endpoints[h] - delta)).sum(axis=-1)
        lengths = np.broadcast_to(sizes, (len(x), len(y), count)).copy()
        lengths[:, :, g], lengths[:, :, h] = new_g.sum(axis=-1), new_h.sum(axis=-1)
        scores = _score(gaps, sides, totals, lengths)

        # 只在上一项得分相同的候选中比较下一项。并列时按固定顺序取第一个。
        choices = np.arange(len(x) * len(y))
        for metric in scores:
            values = metric.ravel()[choices]
            choices = choices[values == values.min()]
        row, col = divmod(choices[0], len(y))
        score = tuple(metric[row, col] for metric in scores)
        if score < best:
            best, swap = score, (x[row], y[col])
    return swap


def optimize_groups(train, drugs, count):
    """从已打乱的药物开始，保持各组大小不变，直到没有严格改善的单次交换。"""
    index = {drug: i for i, drug in enumerate(drugs)}
    left, right, labels = np.array([(index[a], index[b], y) for a, b, y in train]).T
    groups = np.arange(len(drugs)) % count
    # degree[i, c] 统计药物 i 在 c 类训练数据中作为左侧或右侧出现的总次数。
    degree = np.zeros((len(drugs), labels.max() + 1), dtype=np.int32)
    np.add.at(degree, (left, labels), 1)
    np.add.at(degree, (right, labels), 1)
    while (swap := _best_swap(groups, count, left, right, labels, degree)) is not None:
        i, j = swap
        groups[i], groups[j] = groups[j], groups[i]
    return dict(zip(drugs, groups.tolist()))
