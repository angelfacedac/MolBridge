"""INV-005/OPT-002/2、3。只沿主路径前进，每个试选分支提供一条单步经验。"""

import random
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .rollout import empty, selection_limit


@dataclass(frozen=True, slots=True)
class Transition:
    # 同一回合共用一份不可变的选择顺序。只读 depth 之前的模式，不能看到主路径的未来。
    row: int
    history: tuple
    depth: int
    action: int
    reward: float

    @property
    def before(self):
        return self.history[:self.depth]

    @property
    def after(self):
        return (*self.before, self.action)


class Replay:
    """等概率抽取单步经验，循环覆盖最旧的记录。"""

    def __init__(self, capacity, seed):
        self.capacity = capacity
        self.items = []
        self.cursor = 0
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.items)

    def add(self, transition):
        if len(self.items) < self.capacity:
            self.items.append(transition)
        else:
            self.items[self.cursor] = transition
        self.cursor = (self.cursor + 1) % self.capacity

    def sample(self, count):
        return self.rng.sample(self.items, count)


def epsilon_for_epoch(settings, epoch):
    start, end = settings["epsilon_start"], settings["epsilon_end"]
    return start + (end - start) * (epoch - 1) / max(1, settings["epochs"] - 1)


def choose_trials(values, remaining, epsilon, samples, rng):
    """values[0] 是 STOP，模式下标从 0 开始。主动作若为模式，放在试选列表首位。"""
    trials = rng.sample(remaining, min(len(remaining), samples))
    if rng.random() < epsilon:
        return trials[0], trials
    best = values.argmax().item() - 1
    if best < 0:
        return None, trials
    # 从均匀排列中排除主动作后取前 K-1 个，其余模式仍等概率入选。
    others = [i for i in trials if i != best]
    return best, [best, *others[:samples - 1]]


@torch.no_grad()
def collect(online, reward, pair, log_prior, row, label, epsilon, settings, rng, replay):
    """固定本回合参数。并行试选同一前缀上的各个动作，仅主动作改变下一步的状态。"""
    embeddings = online.encode(pair)
    keys = online.action_keys(embeddings)
    selected = empty(pair, embeddings)
    remaining = list(range(pair.size))
    scores = log_prior
    history, steps = [], []
    limit = selection_limit(pair, settings.get("max_patterns"))
    while len(history) < limit:
        values = online(pair, embeddings, selected, keys=keys)[0]
        action, trials = choose_trials(values, remaining, epsilon, settings["samples"], rng)
        ids = torch.tensor(trials, device=scores.device)
        logp = reward(pair.fingerprints(ids)).double().log_softmax(1)
        following = scores + (logp - log_prior)
        gains = following.log_softmax(1)[:, label] - scores.log_softmax(0)[label] - settings["cost"]
        steps.append((trials, gains.tolist()))
        if action is None:
            break
        history.append(action)
        selected[0, action] = True
        remaining.remove(action)
        scores = following[0]

    history = tuple(history)
    for depth, (trials, gains) in enumerate(steps):
        for action, gain in zip(trials, gains, strict=True):
            replay.add(Transition(row, history, depth, action, gain))
    total = sum(steps[t][1][0] for t in range(len(history)))
    return total, len(history), sum(len(ids) for ids, _ in steps)


def state_mask(pair, prefixes):
    mask = torch.zeros((len(prefixes), pair.size), dtype=torch.bool, device=pair.left.fps.device)
    for row, prefix in enumerate(prefixes):
        if prefix:
            mask[row, list(prefix)] = True
    return mask


def _sum_prefix(network, pair, ids, block_size):
    # 超长历史按块求和。反向时重算指纹映射，避免保留所有 4096 维输入。
    def encode(block):
        return network.pattern(pair.fingerprints(block)).sum(0)

    total = pair.left.fps.new_zeros(network.pattern[-1].out_features)
    if not len(ids):
        return total
    for block in ids.split(block_size):
        if torch.is_grad_enabled():
            total = total + checkpoint(encode, block, use_reentrant=False)
        else:
            total = total + encode(block)
    return total


def action_values(network, pairs, prefixes, actions, *, block_size=4096):
    """只为指定动作建计算图。打包已选模式和当前动作，避免对全部候选保留梯度。"""
    regions, fps, sizes = [], [], []
    large = sum(len(prefix) for prefix in prefixes) > block_size
    sums = []
    for pair, prefix, action in zip(pairs, prefixes, actions, strict=True):
        regions.append(pair.regions(state_mask(pair, [prefix])))
        ids = torch.tensor((*prefix, action), device=pair.left.fps.device)
        if large:
            sums.append(_sum_prefix(network, pair, ids[:-1], block_size))
            ids = ids[-1:]
        fps.append(pair.fingerprints(ids))
        sizes.append(len(ids))
    encoded = network.pattern(torch.cat(fps)).split(sizes)
    used = torch.stack(sums if large else [part[:-1].sum(0) for part in encoded])
    chosen = torch.stack([part[-1] for part in encoded])
    state = network.state(torch.cat((torch.cat(regions), used), dim=1))
    return network.score(torch.cat((state, chosen), dim=1)).squeeze(1)


@torch.no_grad()
def targets(online, target, pairs, batch, *, max_patterns=None):
    """γ=1。在线网络从全部合法动作中选，目标网络只对选中的动作估值。"""
    result = torch.tensor([item.reward for item in batch], device=pairs[0].left.fps.device)
    groups = defaultdict(list)
    for i, item in enumerate(batch):
        # 每个试选分支都恰好新增一条。即使主路径提前 STOP，也按该分支的深度判断。
        if item.depth + 1 < selection_limit(pairs[i], max_patterns):
            groups[item.row].append(i)
    indices, choices = [], []
    for group in groups.values():
        pair = pairs[group[0]]
        selected = state_mask(pair, [batch[i].after for i in group])
        h = online.encode(pair)
        # STOP 排在第 0 列，同分时优先停止。候选耗尽的分支已经跳过。
        best = online(pair, h, selected).argmax(1) - 1
        indices.extend(group)
        choices.append(best)
    if choices:
        ids = torch.cat(choices).tolist()
        active = [(i, a) for i, a in zip(indices, ids, strict=True) if a >= 0]
        if active:
            rows, actions = zip(*active)
            # 目标网络对在线网络所选动作的估值可能为负，不再次取 max。
            result[list(rows)] += action_values(target, [pairs[i] for i in rows],
                                                [batch[i].after for i in rows], actions)
    return result


def td_loss(online, target, task, batch, *, max_patterns=None):
    pairs = [task.candidates(task.records[item.row]) for item in batch]
    expected = targets(online, target, pairs, batch, max_patterns=max_patterns)
    predicted = action_values(online, pairs, [item.before for item in batch],
                              [item.action for item in batch])
    return F.huber_loss(predicted, expected)


def validate_limit(limit):
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("max_patterns 需为正整数，或 null 表示不限")


def validate(settings):
    validate_limit(settings.get("max_patterns"))
    for key in ("samples", "replay_capacity", "update_every", "target_sync"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"{key} 必须为正整数")
    if settings["replay_capacity"] < settings["batch_size"]:
        raise ValueError("回放容量不能小于单次更新的经验数")
    if not 0 <= settings["epsilon_end"] <= settings["epsilon_start"] <= 1:
        raise ValueError("需要 0 ≤ epsilon_end ≤ epsilon_start ≤ 1")


class DoubleDQN:
    def __init__(self, task, online, optimizer, settings):
        self.task = task
        self.online = online
        self.optimizer = optimizer
        self.settings = settings
        self.target = deepcopy(online).requires_grad_(False).eval()
        self.replay = Replay(settings["replay_capacity"], settings["seed"])
        self.rng = random.Random(settings["seed"])
        self.updates = 0

    def update(self):
        batch = self.replay.sample(self.settings["batch_size"])
        self.optimizer.zero_grad(set_to_none=True)
        loss = td_loss(self.online, self.target, self.task, batch,
                       max_patterns=self.settings.get("max_patterns"))
        if not torch.isfinite(loss):
            raise FloatingPointError("Double DQN 的 Huber 损失非有限")
        loss.backward()
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.settings["target_sync"] == 0:
            self.target.load_state_dict(self.online.state_dict())
        return loss.item()

    def train_epoch(self, epoch):
        self.online.train()
        settings = self.settings
        epsilon = epsilon_for_epoch(settings, epoch)
        size = len(self.task.records)
        start = perf_counter()
        total = loss_sum = 0.
        count = stopped = transitions = updates = 0
        for n, row in enumerate(torch.randperm(size).tolist(), 1):
            record = self.task.records[row]
            gain, used, added = collect(self.online, self.task.reward, self.task.candidates(record),
                                        self.task.log_prior, row, record.label, epsilon, settings,
                                        self.rng, self.replay)
            total += gain
            count += used
            stopped += used == 0
            transitions += added
            if n % settings["update_every"] == 0 or n == size:
                if len(self.replay) >= settings["batch_size"]:
                    loss_sum += self.update()
                    updates += 1
            if n % 1000 == 0:
                print(f"epoch={epoch} pairs={n}/{size} updates={updates} mean_count={count/n:.3f} "
                      f"return={total/n:.4f} empty={stopped/n:.2%} seconds={perf_counter()-start:.1f}",
                      flush=True)
        return {"train_return": total / size, "train_mean_count": count / size,
                "train_empty_rate": stopped / size, "epsilon": epsilon,
                "td_loss": loss_sum / updates if updates else None,
                "transitions": transitions, "replay_size": len(self.replay),
                "updates": updates, "total_updates": self.updates, "train_seconds": perf_counter() - start}
