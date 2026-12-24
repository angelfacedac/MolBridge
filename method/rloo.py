"""OPT-004/13：对同一药对并行采样多条路径，只比较最终切分收益。"""

import torch
from torch.utils.checkpoint import checkpoint

from .isolated_reward import SideRewards, distinct_cuts
from .model import assemble_pair
from .policy import BridgeInputs, cut_bridges


def _active_logits(policy, pairs, full, rows, removed, step):
    """按当前仍在决策的路径取图。反向传播时只重算打分，不重新采样。"""
    inputs = BridgeInputs(pairs.left_lengths[rows], pairs.bridges[rows])
    current = cut_bridges(full.select(rows), inputs.bridges, removed)
    stop, edges = policy.scores(inputs, current, step)
    unavailable = (inputs.bridges[:, :, 0] < 0) | removed
    return policy.action_logits(stop, edges.masked_fill(unavailable, -torch.inf))


def sample_paths(policy, pairs, full, k):
    """返回 [B, K, M] 删边掩码和 [B, K] 路径对数概率，M 为批内最大桥边数。"""
    valid = pairs.bridges[:, :, 0] >= 0
    batch, width = valid.shape
    count = valid.sum(1)
    removed = valid.new_zeros(batch * k, width)
    log_prob = full.features.new_zeros(batch * k)
    # 同一药对的 K 条路径编号连续，路径编号整除 K 得到原药对行号。
    active = (count > 0).repeat_interleave(k).nonzero(as_tuple=True)[0]
    for step in range(width):
        if not len(active):
            break
        rows = active // k
        if step == 0:
            # 初始图相同，只算 B 份分布，再为每条路径独立抽样。
            stop, edges = policy.scores(pairs, full, 0)
            logits = policy.action_logits(stop, edges.masked_fill(~valid, -torch.inf))
            log_probs = logits.log_softmax(1)[rows]
        else:
            logits = checkpoint(_active_logits, policy, pairs, full, rows, removed[active], step,
                                use_reentrant=False, preserve_rng_state=False)
            log_probs = logits.log_softmax(1)

        action = torch.multinomial(log_probs.exp(), 1)
        chosen = log_probs.gather(1, action).squeeze(1)
        log_prob = log_prob.index_add(0, active, chosen)

        # 0 是主动 STOP，已计入概率。删完最后一条桥边后直接结束。
        action = action.squeeze(1)
        cutting = action > 0
        removed[active[cutting], action[cutting] - 1] = True
        active = active[cutting & (count[rows] > step + 1)]
    return removed.view(batch, k, width), log_prob.view(batch, k)


def loo_advantage(rewards):
    """每条路径的奖励减去同一药对其余 K-1 条路径的均值。"""
    k = rewards.size(1)
    # 先减去共同的偏移，保证所有奖励相等时优势严格为零。
    centered = rewards - rewards[:, :1]
    baseline = (centered.sum(1, keepdim=True) - centered) / (k - 1)
    return centered - baseline


def rloo_batch(policy, judges, pairs, labels, groups, k):
    """同一药对的 K 条路径共用完整图损失。先在路径维度平均，再对药对平均。"""
    full = assemble_pair(pairs)
    removed, log_prob = sample_paths(policy, pairs, full, k)
    rewards = SideRewards(judges, groups, pairs, full, labels).terminal(removed)
    advantage = loo_advantage(rewards)
    loss = -(advantage * log_prob).mean()

    cuts = removed.sum(2).float()
    unique_rows, _, _ = distinct_cuts(removed)
    stats = torch.stack((
        rewards.mean(1).sum(), cuts.mean(1).sum(), (cuts > 0).float().mean(1).sum(),
        rewards.new_tensor(len(unique_rows)), rewards.std(1, correction=0).sum(),
        advantage.ne(0).any(1).sum(),
    ))
    return loss, stats


@torch.no_grad()
def greedy_batch(policy, judges, pairs, labels, groups):
    """验证时每对只贪心切分一次，用最终收益选模。"""
    full = assemble_pair(pairs)
    removed = policy(pairs, full).removed
    rewards = SideRewards(judges, groups, pairs, full, labels).terminal(removed[:, None])
    cuts = removed.sum(1)
    available = (pairs.bridges[:, :, 0] >= 0).sum(1)
    return torch.stack((rewards.sum(), cuts.sum(), (cuts > 0).sum(),
                        (cuts < available).sum(), (available > 0).sum()))
