"""INV-005/OPT-002/1 · 训练结构配对选择策略，或用已选权重重评 Val / Test。"""

import argparse
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp

import torch
import yaml

from method.patterns.selection_training import run


def main(argv=None, *, q_network=False):
    default = "q_selection.yml" if q_network else "selection.yml"
    parser = argparse.ArgumentParser(description="INV-005/OPT-002/2～4 · Double DQN 或全量单步 Q 网络"
                                     if q_network else __doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name(default))
    parser.add_argument("--device")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--reward-checkpoint", type=Path, help="同一奖励权重的新位置，校验 SHA-256")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    overrides = ["lr", "batch_size", "epochs"]
    dqn_keys = ("samples", "replay_capacity", "update_every", "target_sync")
    if q_network:
        parser.add_argument("--block-size", type=int, help="/4 全量监督时每块最多计算的候选数")
        parser.add_argument("--max-patterns", type=int, help="每个药对最多选入几条模式，/3 用 3。重评默认沿用权重的上限")
        parser.add_argument("--samples", type=int, help="每个状态试选的模式数上限")
        parser.add_argument("--replay-capacity", type=int, help="回放池的最大经验条数")
        parser.add_argument("--update-every", type=int, help="每收集多少个药对更新一次")
        parser.add_argument("--target-sync", type=int, help="每多少次优化器更新同步目标网络")
    else:
        overrides.append("samples")
        parser.add_argument("--samples", type=int, help="每步续采的模式路径数，STOP 另计")
        parser.add_argument("--normalize-candidates", action=argparse.BooleanOptionalAction, default=None,
                            help="按剩余模式数校正得分")
    parser.add_argument("--evaluate", type=Path, metavar="BEST_PT")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.split == "test" and args.evaluate is None:
        parser.error("Test 需先指定 --evaluate BEST_PT")
    for name in ("data_root", "output_root", "reward_checkpoint"):
        path = getattr(args, name) or args.config.parent / config[name]
        config[name] = str(path.resolve())
    algorithm = config.get("algorithm", "policy_gradient")
    if (algorithm in ("double_dqn", "full_q")) != q_network:
        parser.error("配置中的算法与训练入口不一致")
    if algorithm == "full_q":
        if any(getattr(args, key) is not None for key in dqn_keys):
            parser.error("/4 全量监督不使用采样、回放或目标网络")
        overrides.append("block_size")
    elif q_network:
        if args.block_size is not None:
            parser.error("--block-size 仅适用于 /4 全量监督")
        overrides.extend(dqn_keys)
    if q_network and args.max_patterns is not None:
        if args.max_patterns < 1:
            parser.error("--max-patterns 必须为正整数")
        config["training"]["max_patterns"] = args.max_patterns
    if not q_network and args.normalize_candidates is not None:
        config["normalize_candidates"] = args.normalize_candidates
    for key in overrides:
        if getattr(args, key) is not None:
            if args.evaluate:
                parser.error("重评不接受训练参数")
            config["training"][key] = getattr(args, key)
        if args.evaluate is None and key != "samples" and config["training"][key] is None:
            parser.error(f"需要指定 --{key.replace('_', '-')}")
    device = args.device or config["device"]
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    config["device"] = device
    root = Path(config["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    name = {"double_dqn": "pattern-q", "full_q": "pattern-full-q"}.get(algorithm, "pattern-selection")
    output = Path(mkdtemp(prefix=f"{name}-{datetime.now():%Y%m%d-%H%M%S}-", dir=root))
    print("输出目录", output, flush=True)
    metrics = run(config, output, evaluate=args.evaluate, split=args.split)
    print(args.split, metrics)


if __name__ == "__main__":
    main()
