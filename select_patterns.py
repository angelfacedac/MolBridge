"""INV-005/OPT-002/1 · 训练结构配对选择策略，或用已选权重重评 Val / Test。"""

import argparse
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp

import torch
import yaml

from method.patterns.selection_training import run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("selection.yml"))
    parser.add_argument("--device")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--reward-checkpoint", type=Path, help="同一奖励权重的新位置，校验 SHA-256")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int)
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
    if args.normalize_candidates is not None:
        config["normalize_candidates"] = args.normalize_candidates
    for key in ("lr", "batch_size", "epochs", "samples"):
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
    output = Path(mkdtemp(prefix=f"pattern-selection-{datetime.now():%Y%m%d-%H%M%S}-", dir=root))
    print("输出目录", output, flush=True)
    metrics = run(config, output, evaluate=args.evaluate, split=args.split)
    print(args.split, metrics)


if __name__ == "__main__":
    main()
