"""MolBridge 训练及独立评估入口。"""

import argparse
import json
from pathlib import Path

import torch
import yaml

from method.data.graph_shuffle import SHUFFLE_SEEDS
from method.local_experiment import finish, search, train_shuffled
from method.train import evaluate_checkpoint, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="配置文件；重评时可用它指定迁移后的数据目录")
    parser.add_argument("--dataset", help="训练数据集，如 Deng、Ryu 或 inductive")
    parser.add_argument("--fold", nargs="+", type=int, help="只训练指定折，如 --fold 0 1")
    parser.add_argument("--device", help="auto、cpu 或 cuda:0")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--search", action="store_true", help="INV-004 第 0 折验证集搜索")
    action.add_argument("--graph-shuffle-seed", type=int, choices=SHUFFLE_SEEDS,
                        help="INV-004/OPT-001/2 固定替换分子图，在 Deng 第 0 折重训并评估")
    action.add_argument("--finish", type=Path, nargs="+", metavar="RUN", help="从各学习率的搜索目录选模并评估指定折")
    parser.add_argument("--lr", type=float, help="仅搜索指定的一个峰值学习率，便于并行运行")
    action.add_argument("--evaluate", type=Path, metavar="BEST_PT", help="从权重重算测试指标")
    args = parser.parse_args()
    shuffled = args.graph_shuffle_seed is not None
    local = args.search or bool(args.finish) or shuffled
    if args.lr is not None and not args.search:
        parser.error("--lr 仅用于 --search")
    config_path = args.config or Path(__file__).with_name("local.yml" if local else "config.yml")
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    data_root = (config_path.parent / config["data_root"]).resolve()
    device_name = args.device or config["device"]
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if args.evaluate:
        if args.dataset or args.fold is not None:
            parser.error("评估的数据集和折号由权重决定，请去掉 --dataset 和 --fold。")
        # 原运行记录保留了训练时使用的绝对数据路径。显式配置优先，用于跨机迁移。
        manifest = args.evaluate.resolve().parent.parent / "run.json"
        if args.config is None and manifest.is_file():
            data_root = Path(json.loads(manifest.read_text(encoding="utf-8"))["data_root"])
            if not data_root.is_dir():
                parser.error(f"原运行的数据目录不存在：{data_root}，请用 --config 指定新位置。")
        evaluate_checkpoint(args.evaluate, data_root, device)
        return

    dataset = args.dataset or config["dataset"]
    if dataset not in config["datasets"]:
        parser.error(f"未知数据集 {dataset}，可选 {list(config['datasets'])}")
    folds = args.fold if args.fold is not None else config["datasets"][dataset]["folds"]
    if len(set(folds)) != len(folds) or any(f not in config["datasets"][dataset]["folds"] for f in folds):
        parser.error("折号重复或超出当前数据集的范围。")

    if local and (dataset != "Deng" or config["training"]["patience"] != 0):
        parser.error("INV-004/OPT-001 使用 Deng，关闭早停")
    if (args.search or shuffled) and (0 not in folds or args.fold not in (None, [0])):
        parser.error("搜索和固定打乱仅在第 0 折运行")
    if "graph_shuffle_seed" in config and not shuffled:
        parser.error("复跑固定打乱配置请指定 --graph-shuffle-seed")

    shuffle = config.pop("shuffle", None)
    if shuffled:
        if shuffle:
            config.pop("learning_rates", None)
            config["output_root"] = shuffle["output_root"]
            config["training"]["lr"] = shuffle["lr"]
        elif "graph_shuffle_seed" not in config:
            parser.error("固定打乱请使用 local.yml 或对应运行的 config.yml")
    elif local and not config.get("learning_rates"):
        parser.error("请使用含 learning_rates 的局部配对配置，默认 local.yml")

    output_root = (config_path.parent / config["output_root"]).resolve()
    if shuffled:
        train_shuffled(config, args.graph_shuffle_seed, data_root, output_root, device)
    elif args.search:
        search(config, data_root, output_root, device, args.lr)
    elif args.finish:
        finish(config, args.finish, folds, data_root, output_root, device)
    elif "learning_rates" in config:
        parser.error("局部配对配置请使用 --search 或 --finish")
    else:
        train(config, dataset, folds, data_root, output_root, device)


if __name__ == "__main__":
    main()
