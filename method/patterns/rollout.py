"""逐药对采样一条主路径。在主路径上比较 STOP 和继续选择，各分支独立续采一次。"""

import torch


def empty(pair, embeddings):
    return torch.zeros((1, pair.size), dtype=torch.bool, device=embeddings.device)


def selection_limit(pair, max_patterns):
    """主路径、反事实下一状态和贪心推理共用同一终止条件。"""
    return pair.size if max_patterns is None else min(pair.size, max_patterns)


@torch.no_grad()
def path(policy, pair, embeddings, *, greedy, keys, max_patterns=None):
    """按决策顺序返回已选模式，遇到 STOP、上限或候选耗尽时结束。"""
    selected = empty(pair, embeddings)
    order = []
    limit = selection_limit(pair, max_patterns)
    while len(order) < limit:
        logits = policy(pair, embeddings, selected, keys=keys)
        # STOP 排在最前，因此贪心决策时和 0 同分也停止。
        choice = logits.argmax(1) if greedy else torch.multinomial(logits.double().softmax(1), 1)
        action = choice.item() - 1
        if action < 0:
            break
        selected[0, action] = True
        order.append(action)
    return order


@torch.no_grad()
def complete(policy, pair, embeddings, selected, keys):
    """每行已执行一个强制动作，原地补齐到 STOP 或耗尽，不再展开反事实。"""
    active = torch.arange(len(selected), device=selected.device)
    while len(active):
        current = selected[active]
        logits = policy(pair, embeddings, current, keys=keys)
        choices = torch.multinomial(logits.double().softmax(1), 1).squeeze(1)
        continuing = choices > 0
        active = active[continuing]
        selected[active, choices[continuing] - 1] = True


def log_distribution(log_prior, evidence, selected):
    return (log_prior + selected.double() @ evidence).log_softmax(-1)


@torch.no_grad()
def action_returns(policy, pair, embeddings, selected, factual, endpoint,
                   log_prior, evidence, label, cost, keys):
    """factual 是主路径模式下标，None 表示主路径在此停止。返回值与 logits 逐列对齐。"""
    start = log_distribution(log_prior, evidence, selected)[0, label]
    size = selected.sum()
    values = evidence.new_zeros(pair.size + 1)  # STOP 回报为 0，非法动作由策略屏蔽。

    def gain(final):
        end = log_distribution(log_prior, evidence, final)[:, label]
        return end - start - cost * (final.sum(1) - size).double()

    remaining = ~selected[0]
    if factual is not None:
        values[1 + factual] = gain(endpoint)[0]
        remaining[factual] = False
    alternatives = remaining.nonzero().flatten()
    # 不构造 N×N 的全量掩码，同一批中只并行展开大小可控的一组分支。
    batch = max(1, min(256, 65536 // pair.size))
    for ids in alternatives.split(batch):
        if len(ids):
            final = selected.expand(len(ids), -1).clone()
            final.scatter_(1, ids[:, None], True)
            complete(policy, pair, embeddings, final, keys)
            values[1 + ids] = gain(final)
    return values


def policy_loss(logits, returns):
    probabilities = logits.double().softmax(-1)
    baseline = (probabilities.detach() * returns).sum(-1, keepdim=True)
    return -(probabilities * (returns - baseline).detach()).sum()


@torch.no_grad()
def all_evidence(reward, pair, log_prior):
    return torch.cat([reward(pair.fingerprints(ids)).double().log_softmax(1) - log_prior
                      for ids in pair.blocks()])


@torch.no_grad()
def sampled_returns(policy, pair, embeddings, keys, logits, selected, factual, endpoint,
                    reward, log_prior, label, cost, samples):
    """STOP 单独精确计入。其余 K 次从条件分布 π(模式 | 继续) 独立有放回抽取。"""
    q = logits[0, 1:].double().softmax(0)
    # 主路径若已继续，其动作恰好来自 q，可作为一条样本复用。
    reuse = int(factual is not None)
    ids = torch.multinomial(q, samples - reuse, replacement=True)
    final = selected.expand(samples, -1).clone()
    if reuse:
        final[0] = endpoint[0]
    final[reuse:].scatter_(1, ids[:, None], True)
    complete(policy, pair, embeddings, final[reuse:], keys)
    if reuse:
        ids = torch.cat((ids.new_tensor([factual]), ids))

    # 只计算这些终点真正使用的模式。相同模式的预测可以复用，重复抽中的动作独立续采。
    used = final.any(0).nonzero().flatten()
    evidence = torch.cat([reward(pair.fingerprints(chunk)).double().log_softmax(1) - log_prior
                          for chunk in used.split(4096)])
    masks = torch.cat((selected, final))[:, used]
    scores = log_distribution(log_prior, evidence, masks)[:, label]
    count = masks.sum(1)
    return ids, scores[1:] - scores[0] - cost * (count[1:] - count[0]).double()


def sampled_loss(logits, ids, returns):
    """STOP 保留真实概率。估计每个模式的优势时排除自身回报，避免自作基线。"""
    logp = logits[0].double().log_softmax(0)
    log_q = logits[0, 1:].double().log_softmax(0).detach()
    values = returns.detach()
    mass = logp[1:].detach().exp().sum()
    stop_advantage = -mass * values.mean()
    others = (values.sum() - values) / (len(values) - 1)
    advantages = values - mass * others
    # 精确求 STOP 项。其他项按 q 采样，以 π(a)/q(a) 加权，只有分子参与反向传播。
    weights = (logp[1:][ids] - log_q[ids]).exp()
    return -logp[0].exp() * stop_advantage - (weights * advantages).mean()


def accumulate(policy, reward, pair, log_prior, label, cost, batch_size, *, samples=None):
    """累加一个药对的梯度，不改变策略参数。返回整条主路径的回报和选择数。"""
    encoded = policy.encode(pair)
    embeddings = encoded.detach().requires_grad_()
    evidence = None
    keys = policy.action_keys(embeddings).detach()
    order = path(policy, pair, embeddings, greedy=False, keys=keys)
    selected = empty(pair, embeddings)
    endpoint = selected.clone()
    endpoint[0, order] = True
    decisions = order if len(order) == pair.size else [*order, None]

    # 各步共用模式编码。先累计对它的梯度，再分块传回编码器，
    # 无需保留整个回合的 4096 维配对输入和逐步计算图。
    for step, action in enumerate(decisions):
        logits = policy(pair, embeddings, selected)
        if samples is not None and pair.size - step > samples:
            ids, returns = sampled_returns(policy, pair, embeddings, keys, logits, selected,
                                           action, endpoint, reward, log_prior, label, cost, samples)
            loss = sampled_loss(logits, ids, returns)
            if step == 0:
                gain = returns[0] if action is not None else returns.new_zeros(())
        else:
            if evidence is None:
                evidence = all_evidence(reward, pair, log_prior)
            returns = action_returns(policy, pair, embeddings, selected, action, endpoint,
                                     log_prior, evidence, label, cost, keys)
            loss = policy_loss(logits, returns)
            if step == 0:
                gain = returns[1 + action] if action is not None else returns[0]
        (loss / batch_size).backward()
        if action is not None:
            selected[0, action] = True
    encoded.backward(embeddings.grad)

    return gain, len(order)


@torch.no_grad()
def greedy_order(policy, pair, *, max_patterns=None):
    embeddings = policy.encode(pair)
    return path(policy, pair, embeddings, greedy=True, keys=policy.action_keys(embeddings),
                max_patterns=max_patterns)


def predict(policy, reward, pair, log_prior, *, max_patterns=None):
    """策略先选完，冻结模型只对最终展示的有序模式计算证据。"""
    order = greedy_order(policy, pair, max_patterns=max_patterns)
    first, scores = selected_scores(pair, reward, log_prior, order)
    return order, first, scores


def selected_scores(pair, reward, log_prior, order):
    prefixes, scores = prefix_scores(pair, reward, log_prior, order, prefix_count=1)
    return prefixes[0] if order else None, scores


@torch.no_grad()
def prefix_scores(pair, reward, log_prior, order, *, prefix_count=3):
    """按原选择顺序复用同一批奖励模型输出，保留前几步的预测及完整得分。"""
    if not order:
        return [], log_prior
    ids = torch.tensor(order, device=log_prior.device)
    scores = log_prior.clone()
    for i, chunk in enumerate(ids.split(4096)):
        fps = pair.fingerprints(chunk)
        log_probs = reward(fps).double().log_softmax(1)
        if i == 0:
            prefixes = log_probs[:1]
            if prefix_count > 1:
                rest = (log_probs[:prefix_count] - log_prior).cumsum(0)[1:]
                prefixes = torch.cat((prefixes, log_prior + rest))
        scores += (log_probs - log_prior).sum(0)
    return prefixes.argmax(1).tolist(), scores
