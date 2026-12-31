"""INV-005/OPT-001/1 · Deng 第 0 折结构配对奖励模型训练和 Meta 重评。"""

import argparse
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp

import torch
import yaml

from method.patterns.data import load_data
from method.patterns.metrics import report
from method.patterns.training import Batches, fit, select
from method.train import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("reward.yml"))
    parser.add_argument("--device", help="auto、cpu 或 cuda:0")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--lr", type=float, help="只训练一个峰值学习率，默认依次运行配置中的各组")
    mode.add_argument("--prepare-only", action="store_true", help="仅生成数据缓存并核对两种基线")
    mode.add_argument("--evaluate", type=Path, nargs="+", metavar="BEST_PT",
                      help="按已保存的 Meta CE 选取最佳权重并重评，可传入多组")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    for name in ("data_root", "output_root"):
        path = getattr(args, name) or args.config.parent / config[name]
        config[name] = str(path.resolve())
    device = args.device or config["device"]
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    config["device"] = device
    data = load_data(config["data_root"])
    print("Train", data.info["train"], "Meta", data.info["meta"], flush=True)

    root = Path(config["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix=f"pattern-reward-{datetime.now():%Y%m%d-%H%M%S}-", dir=root))
    print("输出目录", output, flush=True)
    write_json(output / "data.json", data.info)
    if args.prepare_only:
        baselines = report(data)
        write_json(output / "metrics.json", baselines)
        print("Meta", baselines["all"])
        return

    batches = Batches(data, device, training=not args.evaluate)
    paths = args.evaluate
    if not paths:
        settings = config["training"]
        rates = settings.pop("learning_rates", None) or [settings["lr"]]
        if args.lr is not None:
            rates = [args.lr]
        paths = []
        for rate in rates:
            actual = dict(config, training=dict(settings, lr=rate))
            paths.append(fit(batches, data.info, actual, output / f"lr-{rate}"))
    select(data, batches, paths, output)


if __name__ == "__main__":
    main()
