"""逐药对比较 /3 单模式组与 /4 已保存的 Val 预测，无需重新推理。"""

import argparse
import csv
import json
from pathlib import Path

import yaml


def compare(baseline, full):
    sources = []
    for folder, algorithm in ((baseline, "double_dqn"), (full, "full_q")):
        run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        config = yaml.safe_load((folder / "config.yml").read_text(encoding="utf-8"))
        if (run["status"] != "completed" or run["split"] != "val"
                or run["trained_max_patterns"] != 1 or run["max_patterns"] != 1
                or config["algorithm"] != algorithm):
            raise ValueError(f"{folder} 需要对应算法训练上限为 1 的完整 Val 结果")
        sources.append((run["source"], run["split_sha256"]))
    if sources[0] != sources[1]:
        raise ValueError("两组数据、验证划分或奖励模型不一致")

    # 8 是 /3 每轮的试选上限，272 是到第 34 轮最多能试过的候选数。
    groups = {name: dict(pairs=0, baseline_correct=0, full_correct=0, corrected=0, regressed=0)
              for name in ("all", "1-8", "9-272", ">272")}
    with (baseline / "predictions.csv").open(encoding="utf-8") as old, \
            (full / "predictions.csv").open(encoding="utf-8") as new, \
            (full / "patterns.jsonl").open(encoding="utf-8") as patterns:
        rows = zip(csv.DictReader(old), csv.DictReader(new), patterns, strict=True)
        for i, (a, b, line) in enumerate(rows, 1):
            item = json.loads(line)
            if (any(a[k] != b[k] for k in ("smile_1", "smile_2", "label"))
                    or any(item[k] != b[k] for k in ("smile_1", "smile_2"))
                    or item["prediction"] != int(b["prediction"])):
                raise ValueError(f"第 {i} 个药对的预测与解释未对齐")
            before = a["prediction"] == a["label"]
            after = b["prediction"] == b["label"]
            n = item["candidate_count"]
            group = "1-8" if n <= 8 else "9-272" if n <= 272 else ">272"
            for counts in (groups["all"], groups[group]):
                counts["pairs"] += 1
                counts["baseline_correct"] += before
                counts["full_correct"] += after
                counts["corrected"] += not before and after
                counts["regressed"] += before and not after
    for counts in groups.values():
        delta = counts["corrected"] - counts["regressed"]
        counts["delta_acc"] = delta / counts["pairs"] if counts["pairs"] else None
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("full", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.full), indent=2))
