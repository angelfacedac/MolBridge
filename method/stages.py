"""OPT-004/10 的阶段配置和可复用权重。训练逻辑在 train.py。"""

import hashlib
import json
import math
from pathlib import Path

import torch
from filelock import FileLock

from .isolated_reward import drug_groups, exclude_group
from .model import MolBridge
from .policy import UnifiedBridgePolicy


STAGES = ("reward", "policy", "predictor")
OVERRIDES = ("lr", "epochs", "batch_size", "warmup_epochs")


def resolve_stages(config, folds, base):
    """解析本次要执行的阶段，提前发现依赖缺失，并展开各阶段继承的超参数。"""
    policy = config["policy"]
    stages = config.get("stages", {})
    steps = stages.get("train", [1, 2, 3])
    if (not isinstance(steps, list) or any(type(i) is not int for i in steps)
            or steps not in ([], [1], [2], [3], [1, 2], [2, 3], [1, 2, 3])):
        raise ValueError("stages.train 应按顺序选取连续阶段，或用 [] 仅测试")
    if not steps and config.get("validation_only"):
        raise ValueError("仅测试时请关闭 validation_only")
    if stages.keys() - {"train", *STAGES}:
        raise ValueError("stages 只支持 train、reward、policy 和 predictor")
    # 从第二阶段开始需提供第一阶段目录，从第三阶段开始只需策略，纯评估只需最终权重。
    source = {1: None, 2: "reward", 3: "policy"}[steps[0]] if steps else "predictor"
    result = {"train": steps}
    for number, name in enumerate(STAGES, 1):
        options = dict(stages.get(name, {}))
        key = "checkpoint_dir" if name == "reward" else "checkpoint"
        allowed = {key, *OVERRIDES}
        if name == "reward":
            allowed.add("groups")
        if extra := options.keys() - allowed:
            raise ValueError(f"stages.{name} 未知参数 {sorted(extra)}")
        defaults = dict(config["training"])
        if name == "policy":
            defaults["lr"] = policy["lr"]
        for field in OVERRIDES:
            if options.get(field) is None:
                options[field] = defaults[field]
        if number in steps:
            if any(type(options[k]) is not int or options[k] <= 0 for k in ("epochs", "batch_size")):
                raise ValueError(f"stages.{name} 的 epochs 和 batch_size 必须为正整数")
            if type(options["warmup_epochs"]) is not int or not 0 <= options["warmup_epochs"] < options["epochs"]:
                raise ValueError(f"stages.{name} 要求 0 <= warmup_epochs < epochs")
            lr = options["lr"]
            if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
                raise ValueError(f"stages.{name}.lr 必须为有限正数")

        required = name == source
        path = options.get(key)
        if required and not path:
            raise ValueError(f"请提供 stages.{name}.{key}")
        if path:
            if number in steps and number != 1:
                raise ValueError(f"本次训练 {name}，请移除该阶段的 checkpoint 或跳过该阶段")
            path = str((base / path).resolve())
            if (required or number in steps) and len(folds) > 1 and "{fold}" not in path:
                raise ValueError("单个权重路径请指定 --fold，多折路径请用 {fold} 占位")
        options[key] = path
        result[name] = options

    groups = result["reward"].get("groups")
    all_groups = list(range(policy["reward_groups"]))
    if groups is None:
        groups = all_groups
    if 1 in steps:
        if (not isinstance(groups, list) or not groups
                or any(type(k) is not int or k not in all_groups for k in groups)
                or len(set(groups)) != len(groups)):
            raise ValueError("stages.reward.groups 需要有效且不重复的组号")
        if 2 in steps and sorted(groups) != all_groups:
            raise ValueError("继续训练策略需要所有奖励预测器，分组并行时请只执行 [1]")
    result["reward"]["groups"] = groups
    return result


def stage_config(config, name):
    """保留全局配置，单独覆盖当前阶段的训练设置。"""
    overrides = {k: config["stages"][name][k] for k in OVERRIDES}
    return {**config, "training": {**config["training"], **overrides}}


def stage_path(path, fold):
    return Path(path.replace("{fold}", str(fold)))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_context(actual, expected, path):
    for key, value in expected.items():
        if actual.get(key) != value:
            raise ValueError(f"{path} 的 {key} 与本次运行不一致")


def reward_partition(root, context, records, config, *, create):
    """同一目录只分组一次。写入时核对训练设置，复用时只核对数据和分组。"""
    plan = root / "reward_plan.json"
    mapping = root / "drug_groups.json"
    expected = dict(context, groups=config["policy"]["reward_groups"])
    if create:
        expected.update(model=config["model"], training=config["training"])
        root.mkdir(parents=True, exist_ok=True)
        with FileLock(str(root / ".partition.lock")):
            if not plan.exists():
                if mapping.exists() or any(root.glob("reward-*")):
                    raise ValueError(f"{root} 已有其他运行的分组或权重，请指定新目录")
                groups = drug_groups(records["train"], records["val"], config["training"]["seed"], expected["groups"])
                mapping.write_text(json.dumps(groups, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                expected["groups_sha256"] = sha256(mapping)
                plan.write_text(json.dumps(expected, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if not plan.is_file() or not mapping.is_file():
        raise FileNotFoundError(f"{root} 缺少第一阶段的 reward_plan.json 或 drug_groups.json")
    metadata = json.loads(plan.read_text(encoding="utf-8"))
    check_context(metadata, {**expected, "groups_sha256": sha256(mapping)}, plan)
    return json.loads(mapping.read_text(encoding="utf-8"))


def load_rewards(root, count, device, train, groups):
    """仅接收同一分组下已完成选模的预测器，避免读取并行任务的中间权重。"""
    judges, seen_labels = [], []
    plan_hash = sha256(root / "reward_plan.json")
    for k in range(count):
        folder = root / f"reward-{k}"
        path = folder / "best.pt"
        info = folder / "split_info.json"
        if not info.is_file() or not path.is_file():
            raise FileNotFoundError(f"{folder} 未完成训练或缺少权重")
        metadata = json.loads(info.read_text(encoding="utf-8"))
        check_context(metadata, {"excluded_group": k, "plan_sha256": plan_hash,
                                 "checkpoint_sha256": sha256(path)}, info)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        labels = {row.label for row in exclude_group(train, groups, k)}
        missing = set(range(saved["model_args"]["num_classes"])) - labels
        check_context(metadata, {"missing_train_labels": sorted(missing)}, info)
        model = MolBridge(**saved["model_args"])
        model.load_state_dict(saved["weights"])
        judges.append(model.to(device).requires_grad_(False).eval())
        seen_labels.append(labels)
    return judges, seen_labels


def load_policy(path, context, device):
    """按已训练的策略架构恢复权重，第三阶段不读取第一阶段的任何文件。"""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    check_context(saved, {**context, "policy_objective": "isolated_reinforce"}, path)
    if "weights" in saved:
        raise ValueError(f"请提供第二阶段的 policy.pt，当前文件为最终预测器 {path}")
    policy = UnifiedBridgePolicy(**saved["policy_args"])
    policy.load_state_dict(saved["policy_weights"])
    return policy.to(device).requires_grad_(False).eval(), saved
