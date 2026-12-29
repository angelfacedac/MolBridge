"""OPT-004/17 参数空间探索。每次扰动覆盖一个完整回合，奖励为负 Meta CE。"""

import csv
from time import perf_counter

import torch
from torch.nn import functional as F

from .extraction import Extractor, PARAMETERS
from .ridge import Proxy, refit_ce


class SubgraphScorer:
    def __init__(self, graphs, train, meta, classes):
        rows = train + meta
        self.extractor = Extractor(graphs, rows)
        self.size = len(rows)
        device = graphs.device
        labels = torch.tensor([r.label for r in rows], device=device)
        self.labels = F.one_hot(labels[:len(train)], classes).double()
        self.targets = labels[len(train):]
        self.eye = torch.eye(512, dtype=torch.double, device=device)
        # 对每个可达子图只算一次有序拼接后的左右投影，策略变化时按选择结果取行。
        z = self.extractor.bank.normalized @ Proxy(device).projection
        self.first, self.second = z.chunk(2, dim=-1)
        self.sizes = torch.tensor([len(p.fragments) for p in self.extractor.bank.parts], device=device)

    @torch.no_grad()
    def __call__(self, weights):
        selected = self.extractor.select(weights)
        left, right = selected.unbind(-1)
        pairs = (self.first[left] + self.second[right]).relu_()
        loss = refit_ce(pairs[None], self.labels, self.targets, self.eye)[0]
        return loss, selected

    def stats(self, selected):
        steps = self.sizes[selected].sum(1) - 2
        train, meta = steps.float().split([len(self.labels), len(self.targets)])
        return [train.mean().item(), meta.mean().item(), (meta == 0).float().mean().item()]


@torch.no_grad()
def pgpe_step(center, optimizer, scorer, paths, sigma, independent, generator):
    """正负扰动只改变策略，拟合数据、固定投影和岭回归正则保持一致。"""
    shape = (scorer.size, len(center)) if independent else center.shape
    gradient = torch.zeros_like(center)
    losses = []
    for _ in range(paths):
        eps = torch.randn(shape, generator=generator, device=center.device)
        plus, _ = scorer(center + sigma * eps)
        minus, _ = scorer(center - sigma * eps)
        losses.extend([plus, minus])
        # 独立对照的联合对数概率是各药对之和。所有分布都以同一个 center 为均值。
        direction = eps.sum(0) if independent else eps
        gradient.add_((minus - plus) * direction)
    gradient.div_(2 * paths * sigma)
    losses = torch.stack(losses)
    if not torch.isfinite(losses).all() or not torch.isfinite(gradient).all():
        raise FloatingPointError("PGPE 的 Meta 交叉熵或梯度出现非有限值")
    # Adam 默认最小化。gradient 是期望奖励 -CE 的上升方向。
    center.grad = -gradient
    optimizer.step()
    return gradient.norm().item(), losses.min().item()


def search_subgraphs(options, seed, graphs, train, meta, context, directory):
    scorer = SubgraphScorer(graphs, train, meta, context["num_classes"])
    paths, sigma = options["paths"], options["sigma"]
    independent = options["exploration"] == "independent"
    generator = torch.Generator(device=graphs.device).manual_seed(seed + 1)
    center = torch.nn.Parameter(torch.zeros(PARAMETERS, device=graphs.device))
    optimizer = torch.optim.Adam([center], lr=options["lr"])
    best_path = directory / "best_policy.pt"
    best_ce, best_step = float("inf"), 0
    fits = 2 * paths + 1
    with (directory / "policy_history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["episode", "meta_ce", "train_mean_expansions", "meta_mean_expansions",
                         "meta_seed_only_rate", "sample_min_ce", "fits", "grad_norm", "seconds"])
        for episode in range(1, options["episodes"] + 1):
            start = perf_counter()
            norm, sampled = pgpe_step(center, optimizer, scorer, paths, sigma, independent, generator)
            loss, selected = scorer(center)
            if not torch.isfinite(loss):
                raise FloatingPointError("中心策略的 Meta 交叉熵出现非有限值")
            ce = loss.item()
            if ce < best_ce:
                best_ce, best_step = ce, episode
                temporary = best_path.with_suffix(".tmp")
                torch.save(dict(**context, mode="subgraphs", exploration=options["exploration"],
                                episode=episode, meta_ce=ce, center=center.detach().cpu()), temporary)
                temporary.replace(best_path)
            train_steps, meta_steps, seed_only = scorer.stats(selected)
            seconds = perf_counter() - start
            writer.writerow([episode, ce, train_steps, meta_steps, seed_only, sampled, fits, norm, seconds])
            stream.flush()
            print(f"episode={episode} meta_ce={ce:.8f} expansions={meta_steps:.3f} "
                  f"seed_only={seed_only:.4f} grad={norm:.3g} seconds={seconds:.1f}", flush=True)
    return best_path, dict(updates=options["episodes"], best_episode=best_step, meta_ce=best_ce,
                           fits=fits * options["episodes"])
