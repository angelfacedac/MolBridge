"""INV-005/OPT-002/4。只从空集试选一次，每个药对的全部模式等权监督。"""

from time import perf_counter

import torch
from torch.nn import functional as F


def validate(settings):
    limit = settings.get("max_patterns")
    if type(limit) is not int or limit != 1:
        raise ValueError("full_q 只支持 max_patterns=1")
    if type(settings.get("block_size")) is not int or settings["block_size"] < 1:
        raise ValueError("block_size 必须为正整数")
    unused = {"samples", "epsilon_start", "epsilon_end", "replay_capacity",
              "update_every", "target_sync"}.intersection(settings)
    if unused:
        raise ValueError(f"full_q 不使用探索、回放或目标网络参数 {sorted(unused)}")


@torch.no_grad()
def rewards(reward, pair, label, log_prior, cost, block_size):
    """该药对在空集上分别选每条候选的收益，顺序与 Candidates.describe 一致。"""
    targets = []
    for ids in pair.blocks(block_size):
        logp = reward(pair.fingerprints(ids)).double().log_softmax(1)
        targets.append((logp[:, label] - log_prior[label] - cost).float())
    return torch.cat(targets)


def score_blocks(policy, pairs, block_size):
    """复用 /3 空集状态与模式投影。按药对、左结构、右结构的顺序逐块打分。"""
    left, right = policy.project(torch.cat([p.left.fps for p in pairs]),
                                 torch.cat([p.right.fps for p in pairs]))
    a = torch.stack([p.left.total for p in pairs])
    b = torch.stack([p.right.total for p in pairs])
    empty = a.new_zeros((len(pairs), policy.pattern[-1].out_features))
    state = policy.state(torch.cat((torch.zeros_like(a), a, torch.zeros_like(b), b, empty), dim=1))

    # 只记录各药对的区间。即使一批内含很大的笛卡尔积，也只展开当前块的下标。
    sizes = torch.tensor([[p.size, len(p.left.keys), p.width] for p in pairs], device=a.device)
    ends = sizes.cumsum(0)
    starts = ends - sizes
    total = sum(p.size for p in pairs)
    boundaries = ends[:, 0].contiguous()
    for start in range(0, total, block_size):
        ids = torch.arange(start, min(start + block_size, total), device=a.device)
        row = torch.bucketize(ids, boundaries, right=True)
        local = ids - starts[row, 0]
        width = sizes[row, 2]
        i = starts[row, 1] + local // width
        j = starts[row, 2] + local % width
        pattern = policy.pattern[3]((left[i] + right[j]).relu())
        values = policy.score(torch.cat((state[row], pattern), dim=1)).squeeze(1)
        yield values, sizes[row, 0]


@torch.no_grad()
def greedy_order(policy, pair, block_size):
    scores = torch.cat([q for q, _ in score_blocks(policy, [pair], block_size)])
    # STOP 在首位，零分平局时优先停止。
    choice = torch.cat((scores.new_zeros(1), scores)).argmax().item()
    return [choice - 1] if choice else []


def accumulate(policy, pairs, targets, block_size):
    """每条损失除以本药对的候选总数和实际批量。多个块共享投影，整批只更新一次。"""
    expected = torch.cat(targets)
    loss = expected.new_zeros(())
    scores = []
    offset = 0
    for values, counts in score_blocks(policy, pairs, block_size):
        end = offset + len(values)
        errors = F.huber_loss(values, expected[offset:end], reduction="none")
        part = (errors / counts).sum() / len(pairs)
        part.backward(retain_graph=end < len(expected))
        loss += part.detach()
        scores.append(values.detach())
        offset = end

    # 记录更新前贪心策略的平均收益。STOP 的价值固定为零，不参与回归。
    chunks = torch.cat(scores).split([p.size for p in pairs])
    best, decisions = zip(*(x.max(dim=0) for x in chunks))
    chosen = torch.cat([r.gather(0, i.view(1)) for r, i in zip(targets, decisions, strict=True)])
    used = torch.stack(best) > 0
    return loss, chosen.masked_fill(~used, 0).sum(), used.sum()


class FullQ:
    def __init__(self, task, policy, optimizer, settings):
        self.policy = policy
        self.optimizer = optimizer
        self.settings = settings
        self.pairs = []
        self.targets = []
        start = perf_counter()
        for i, row in enumerate(task.records, 1):
            pair = task.candidates(row)
            self.pairs.append(pair)
            self.targets.append(rewards(task.reward, pair, row.label, task.log_prior,
                                        settings["cost"], settings["block_size"]))
            if i % 5000 == 0:
                print(f"cache pairs={i}/{len(task.records)}", flush=True)
        self.total = sum(p.size for p in self.pairs)
        if not torch.isfinite(torch.cat(self.targets)).all():
            raise FloatingPointError("全量单步奖励非有限")
        print(f"cached pairs={len(self.pairs)} candidates={self.total} "
              f"seconds={perf_counter() - start:.2f}", flush=True)

    def train_epoch(self, epoch):
        self.policy.train()
        size = len(self.pairs)
        totals = self.targets[0].new_zeros(3, dtype=torch.float64)
        batches = torch.randperm(size).split(self.settings["batch_size"])
        start = perf_counter()
        for step, batch in enumerate(batches, 1):
            rows = batch.tolist()
            self.optimizer.zero_grad(set_to_none=True)
            loss, gain, used = accumulate(self.policy, [self.pairs[i] for i in rows],
                                          [self.targets[i] for i in rows], self.settings["block_size"])
            if not torch.isfinite(loss):
                raise FloatingPointError("全量 Q 网络 Huber 损失非有限")
            self.optimizer.step()
            totals += torch.stack((loss * len(rows), gain, used))
            if step % 250 == 0:
                print(f"epoch={epoch} batches={step}/{len(batches)} "
                      f"seconds={perf_counter() - start:.2f}", flush=True)
        loss, gain, used = (totals / size).tolist()
        return {"train_huber": loss, "train_return": gain, "train_mean_count": used,
                "train_empty_rate": 1 - used, "candidates": self.total,
                "updates": len(batches), "train_seconds": perf_counter() - start}
