"""按课程方案执行 E1/E2/E3 和固定预算的增强对照。"""

import argparse
import json
from pathlib import Path

from clean import DEFAULT_DATA_DIR
from src.evaluate import evaluate_model, run_baselines
from src.train import train


RUN_NAMES = ("E1", "E2", "E3", "E_aug_control", "E_aug")
CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "experiments.json"


def experiment_configs(seed, small_batch=False):
    raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    e1 = {**raw["textcnn"], "seed": seed}
    e2 = {**raw["bert"], "seed": seed}
    if small_batch:
        e2.update(batch_size=4, accumulation=4)
    e3 = {**e2, "model": {**e2["model"], "attention": True}}
    control = {**e2, "epochs": e2["augmentation_epochs"], "patience": 0}
    return {"E1": e1, "E2": e2, "E3": e3, "E_aug_control": control,
            "E_aug": {**control, "augmentation": 0.5}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "evaluate"])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--small-batch", action="store_true", help="BERT 实验使用批大小 4、梯度累积 4")
    parser.add_argument("--only", choices=RUN_NAMES, help="只训练或评估指定模型")
    parser.add_argument("--epochs", type=int, help="在单独的实验目录测算 E2 的每轮耗时")
    args = parser.parse_args()
    configs = experiment_configs(args.seed, args.small_batch)
    if args.epochs is not None:
        if args.action != "train" or args.only != "E2" or args.epochs < 1:
            parser.error("--epochs 只用于 --only E2 的预跑，且必须为正数")
        configs["E2"] = {**configs["E2"], "epochs": args.epochs, "patience": 0}
    names = [args.only] if args.only else list(configs)

    if args.action == "train":
        for name in names:
            run_dir = args.runs_dir / name
            paired = name in {"E3", "E_aug_control", "E_aug"}
            initial = args.runs_dir / "E2" / "initial.pt" if paired else None
            if initial is not None and not (initial.is_file() and (initial.parent / "summary.json").is_file()):
                parser.error(f"请先完成同一实验目录的 E2，再训练 {name}")
            train(args.data_dir, run_dir, configs[name], initial_from=initial,
                  save_initial=name == "E2" and args.epochs is None)
    else:
        metrics_dir = args.runs_dir / "metrics"
        if not args.only:
            run_baselines(args.data_dir, metrics_dir)
        for name in names:
            evaluate_model(args.data_dir, args.runs_dir / name, metrics_dir / name, configs[name]["batch_size"])


if __name__ == "__main__":
    main()
