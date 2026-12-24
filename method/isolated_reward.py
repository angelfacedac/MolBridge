"""OPT-004/10：按药物分组，分别由没见过该侧药物的预测器给切分打分。"""

import random

import torch
from torch.utils.data import DataLoader, StackDataset

from .data import DrugPairDataset, collate_pairs
from .discounted_reward import discounted_loss
from .metrics import batch_loss
from .model import PairGraph, assemble_pair
from .reward_groups import optimize_groups


def drug_groups(train, val, seed, count):
    """先固定训练药物的分组，验证集独有药物不影响训练分组。"""
    rng = random.Random(seed)
    drugs = sorted({s for row in train for s in row[:2]})
    if len(drugs) < count:
        raise ValueError("训练药物数不能小于奖励预测器的组数")
    rng.shuffle(drugs)
    groups = optimize_groups(train, drugs, count)
    for drug in sorted({s for row in val for s in row[:2]} - groups.keys()):
        groups[drug] = rng.randrange(count)
    return groups


def exclude_group(records, groups, group):
    """训练和选模都排除任意一侧属于留出组的药对。"""
    return [row for row in records if groups[row.smile_1] != group and groups[row.smile_2] != group]


def _collate_groups(samples):
    molecules, group_ids = zip(*samples)
    return *collate_pairs(molecules), torch.tensor(group_ids)


def reward_ids(records, groups, seen_labels):
    """用 -1 屏蔽未见过目标类别的那一侧。保留药对和另一侧的原始收益。"""
    def judge(drug, label):
        k = groups[drug]
        return k if label in seen_labels[k] else -1

    return [(judge(a, y), judge(b, y)) for a, b, y in records]


def grouped_loader(records, cache, settings, ids, *, shuffle=False):
    # 掩码后的预测器编号随样本一起打乱，仅供评分，不作为策略输入。
    dataset = StackDataset(DrugPairDataset(records, cache), ids)
    return DataLoader(dataset, batch_size=settings["batch_size"], shuffle=shuffle,
                      num_workers=settings["num_workers"], collate_fn=_collate_groups)


class SideRewards:
    """每个预测器一次处理分配给它的所有侧，完整图损失在一条路径中只算一次。"""

    @torch.no_grad()
    def __init__(self, judges, groups, pairs, full, labels):
        self.parts = []
        self.batch_size = len(labels)
        # -1 不匹配任何预测器，该侧收益保持为零。同组的两侧也各自评分。
        for group, judge in enumerate(judges):
            rows, sides = (groups == group).nonzero(as_tuple=True)
            if not len(rows):
                continue
            rows, sides = rows.to(labels.device), sides.to(labels.device)
            split = pairs.left_lengths[rows]
            padding = full.padding[rows]
            flat = (~padding).flatten().nonzero(as_tuple=True)[0]
            graph = PairGraph(full.features[rows], full.bonds[rows], padding, flat)
            target = labels[rows]
            before = batch_loss(judge.predict_graph(graph, split), target, reduction="none")
            # 化学键图两侧互不相连，按邻接矩阵的行取该侧即可保留双向边。
            atoms = torch.arange(pairs.max_atoms, device=labels.device)
            use_cut = (atoms < split[:, None]) == (sides[:, None] == 0)
            self.parts.append((judge, rows, sides, graph, split, target, before, use_cut))

    @torch.no_grad()
    def __call__(self, current):
        """返回 [药对数, 2] 的累计切分收益。评价某侧时另一侧始终用完整图。"""
        rewards = current.bonds.new_zeros(self.batch_size, 2)
        for judge, rows, sides, full, split, target, before, use_cut in self.parts:
            bonds = torch.where(use_cut.unsqueeze(-1), current.bonds[rows], full.bonds)
            scores = judge.predict_graph(full._replace(bonds=bonds), split)
            rewards[rows, sides] = before - batch_loss(scores, target, reduction="none")
        return rewards


def isolated_path(policy, judges, pairs, labels, groups, *, sample, discount):
    """策略看两侧的真实切分状态，分侧评分仅用于计算奖励。"""
    full = assemble_pair(pairs)
    score = SideRewards(judges, groups, pairs, full, labels)
    reward = full.features.new_zeros(len(labels))
    cuts = torch.zeros_like(labels)
    trajectory = []
    for step in policy.steps(pairs, full, sample=sample):
        count = step.removed.sum(1)
        changed = count > cuts
        if changed.any():
            reward = torch.where(changed, score(step.graph).sum(1), reward)
        # 主动 STOP 保留当前收益，已结束的样本不再累计。
        trajectory.append((step.log_prob, torch.where(step.active, reward, 0.0)))
        cuts = count
    loss, returns = discounted_loss(trajectory, reward, discount)
    return loss, reward, cuts, returns
