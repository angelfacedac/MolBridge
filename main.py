"""MolBridge 训练及独立评估入口。"""

import argparse
import json
from pathlib import Path

import torch
import yaml

from method.train import evaluate_checkpoint, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="配置文件；重评时可用它指定迁移后的数据目录")
    parser.add_argument("--dataset", help="训练数据集，如 Deng、Ryu 或 inductive")
    parser.add_argument("--fold", nargs="+", type=int, help="只训练指定折，如 --fold 0 1")
    parser.add_argument("--device", help="auto、cpu 或 cuda:0")
    parser.add_argument("--evaluate", type=Path, metavar="BEST_PT", help="从权重重算测试指标")
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--brics", action="store_true", help="/11 按 BRICS 切分，只训练预测器")
    variant.add_argument("--alternating-rloo", action="store_true", help="/14 每批交替训练，RLOO 比较两侧最终切法")
    variant.add_argument("--counterfactual", action="store_true", help="/15 用 Meta 上的反事实收益学习 BRICS 切分")
    variant.add_argument("--global-rules", action="store_true", help="/16 跨药物共享 BRICS 接回规则")
    variant.add_argument("--random-rules", action="store_true", help="/16 等拟合预算的随机规则对照")
    variant.add_argument("--subgraphs", choices=["shared", "independent", "random"],
                         help="/17 共享探索、独立探索或按共享策略匹配片段数的随机对照")
    parser.add_argument("--sigma", type=float, help="/17 PGPE 各参数的扰动标准差，默认 0.05")
    parser.add_argument("--paths", type=int, help="/16 主路径数或 /17 扰动方向数 K，默认 4")
    parser.add_argument("--episodes", type=int, help="/15～17 策略更新次数")
    parser.add_argument("--policy-lr", type=float, help="/15～17 策略的 Adam 学习率")
    parser.add_argument("--stages", nargs="+", type=int, help="/10 选阶段 1～3，/15～17 选 1 学策略、2 训预测器")
    parser.add_argument("--reward-groups", nargs="+", type=int, help="第一阶段要训练的组号，如 0")
    parser.add_argument("--reward-dir", type=Path, help="第一阶段共享输出目录或第二阶段输入目录")
    parser.add_argument("--policy-checkpoint", type=Path, help="训练最终预测器时使用的策略权重")
    args = parser.parse_args()
    config_path = args.config or Path(__file__).with_name("config.yml")
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    rules = args.global_rules or args.random_rules
    counterfactual = args.counterfactual or rules or args.subgraphs is not None
    if args.evaluate and (args.brics or args.alternating_rloo or counterfactual):
        parser.error("重评会自动沿用权重中保存的切分方式，请去掉训练变体参数。")
    if args.paths is not None and not (rules or args.subgraphs):
        parser.error("--paths 仅用于 /16、/17")
    if args.sigma is not None and not args.subgraphs:
        parser.error("--sigma 仅用于 /17")
    if args.subgraphs and args.stages == [2] and any(
        v is not None for v in (args.paths, args.sigma, args.policy_lr, args.episodes)
    ):
        parser.error("单独执行 /17 第二阶段时请去掉策略搜索参数")
    if not counterfactual and (args.episodes is not None or args.policy_lr is not None):
        parser.error("--episodes 和 --policy-lr 仅用于 /15～17")
    if counterfactual:
        if args.reward_groups is not None or args.reward_dir is not None:
            parser.error("/15～17 不使用奖励预测器分组")
        options = config.setdefault("counterfactual", {})
        if args.subgraphs:
            options.update(mode="subgraphs", exploration=args.subgraphs)
        elif rules:
            options["mode"] = "random_rules" if args.random_rules else "global_rules"
        elif options.get("mode", "pair") != "pair":
            parser.error("--counterfactual 对应 /15，请检查配置中指定的模式")
        for name, value in (("stages", args.stages), ("episodes", args.episodes), ("lr", args.policy_lr),
                            ("paths", args.paths), ("sigma", args.sigma),
                            ("checkpoint", str(args.policy_checkpoint.resolve()) if args.policy_checkpoint else None)):
            if value is not None:
                options[name] = value
        config.update(policy=None, brics=False)
        config.pop("stages", None)
        if args.fold is None:
            args.fold = [0]
    if args.brics:
        config.update(brics=True, policy=None)
        config.pop("stages", None)
    if args.alternating_rloo:
        policy = config.get("policy")
        if not policy:
            parser.error("/14 需要先在配置中提供 policy 网络参数")
        policy.update(mode="unified_softmax", objective="alternating_reinforce", estimator="rloo",
                      sample_for_predictor=True, pretrain_epochs=0)
        policy["model"]["max_cuts"] = None

    if not counterfactual and any(v is not None for v in (
        args.stages, args.reward_groups, args.reward_dir, args.policy_checkpoint
    )):
        if args.evaluate or (config.get("policy") or {}).get("objective") != "isolated_reinforce":
            parser.error("分阶段参数只用于 /10 训练，不能和 --evaluate 混用")
        stages = config.setdefault("stages", {})
        if args.stages is not None:
            stages["train"] = args.stages
        if args.reward_groups is not None:
            stages.setdefault("reward", {})["groups"] = args.reward_groups
        if args.reward_dir is not None:
            stages.setdefault("reward", {})["checkpoint_dir"] = str(args.reward_dir.resolve())
        if args.policy_checkpoint is not None:
            stages.setdefault("policy", {})["checkpoint"] = str(args.policy_checkpoint.resolve())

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
    output_root = (config_path.parent / config["output_root"]).resolve()
    train(config, dataset, folds, data_root, output_root, device, config_dir=config_path.parent)


if __name__ == "__main__":
    main()
