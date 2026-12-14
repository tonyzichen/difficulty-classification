"""从现成数据划分、训练日志和测试指标绘制报告图表。"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from clean import DEFAULT_DATA_DIR, LABELS
from src.common import write_csv
from src.data import read_split


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, directory, name):
    fig.tight_layout()
    fig.savefig(directory / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def loss_curves(histories, fig_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, rows in histories.items():
        epochs = [int(row["epoch"]) for row in rows]
        line, = axes[0].plot(epochs, [float(row["train_loss"]) for row in rows], label=f"{name} Train")
        axes[0].plot(epochs, [float(row["valid_loss"]) for row in rows], "--",
                     color=line.get_color(), label=f"{name} Valid")
        axes[1].plot(epochs, [float(row["valid_macro_f1"]) for row in rows], label=name)
    for ax, title in zip(axes, ("训练和验证损失", "验证集 Macro-F1")):
        ax.set(title=title, xlabel="Epoch")
        ax.legend(fontsize=8)
    save(fig, fig_dir, "F3_curves")


def draw_confusion(ax, matrix, title):
    ax.imshow(matrix, cmap="Blues")
    for i, row in enumerate(matrix):
        for j, count in enumerate(row):
            ax.text(j, i, str(count), ha="center", va="center",
                    color="white" if count > 0.6 * max(map(max, matrix)) else "black")
    ax.set(title=title, xticks=range(3), xticklabels=LABELS, yticks=range(3), yticklabels=LABELS,
           xlabel="预测", ylabel="真实")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--font-file", type=Path, help="可选中文字体文件")
    args = parser.parse_args()
    if args.font_file:
        font_manager.fontManager.addfont(args.font_file)
        plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=args.font_file).get_name()]
    else:
        plt.rcParams["font.sans-serif"] = ["Songti SC", "Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    root = args.runs_dir
    metrics_dir = root / "metrics"
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    names = ["B0", "B1", "B2", "E1", "E2", "E3", "E_aug_control", "E_aug"]
    reports = {name: read_json(metrics_dir / name / "metrics.json")
               for name in names if (metrics_dir / name / "metrics.json").is_file()}
    if len(reports) != len(names):
        parser.error("请先完成核心实验及规则基线的测试集评估")
    histories = {name: read_csv(root / name / "history.csv")
                 for name in reports if (root / name / "history.csv").is_file()}
    summaries = {name: read_json(root / name / "summary.json") for name in histories}

    # F1 三个划分的难度分布与来源分布。
    datasets = {}
    for split in ("train", "valid", "test"):
        rows = read_split(args.data_dir, split)
        datasets[split] = {
            "label_counts": Counter(LABELS[row["label_id"]] for row in rows),
            "source_counts": Counter(row["source"] for row in rows),
        }
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sources = sorted({name for info in datasets.values() for name in info["source_counts"]})
    for ax, field, labels in zip(axes, ("label_counts", "source_counts"), (LABELS, sources)):
        bottom = [0] * len(datasets)
        for label in labels:
            counts = [info[field].get(label, 0) for info in datasets.values()]
            ax.bar(datasets.keys(), counts, bottom=bottom, label=label)
            bottom = [a + b for a, b in zip(bottom, counts)]
        ax.set(ylabel="题目数量")
        ax.legend()
    save(fig, figures, "F1_data_distribution")

    # F2 截断前的长度，含特殊标记。
    rows = read_csv(metrics_dir / "E2" / "lengths.csv")
    lengths = [int(row["tokens"]) for row in rows]
    truncated = sum(int(row["truncated"]) for row in rows)
    config = read_json(root / "E2" / "config.json")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(lengths, bins=45, color="#3d77ae")
    ax.axvline(config["max_length"], linestyle="--", color="#bd4b46")
    ax.set(title=f"E2 测试题长度 · 截断比例 {truncated / len(rows):.1%}", xlabel="Token 数", ylabel="题目数量")
    save(fig, figures, "F2_token_lengths")
    loss_curves(histories, figures)

    # F4 分别提供 E2/E3 的总体与分来源混淆矩阵。
    sources = list(reports["E2"]["by_source"])
    fig, axes = plt.subplots(2, len(sources) + 1, figsize=(3.6 * (len(sources) + 1), 6.5))
    for row, name in enumerate(("E2", "E3")):
        report = reports[name]
        for column, (label, data) in enumerate([("总计", report["overall"]), *report["by_source"].items()]):
            draw_confusion(axes[row, column], data["confusion"], f"{name} {label}")
    save(fig, figures, "F4_confusion")

    # F5 基线与核心模型指标，QWK 可取负值。
    fields = ("macro_f1", "accuracy", "mae", "qwk")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    compare = {name: reports[name]["overall"] for name in names[:6]}
    for ax, field in zip(axes.flat, fields):
        ax.bar(list(compare), [values[field] if values[field] is not None else float("nan")
                               for values in compare.values()])
        ax.set(title=field)
    save(fig, figures, "F5_comparison")
    write_csv(metrics_dir / "comparison.csv", [
        {"experiment": name,
         **{key: val for key, val in report["overall"].items() if key not in {"per_class", "confusion"}},
         "parameters": summaries.get(name, {}).get("parameters"),
         "mean_epoch_seconds": summaries.get(name, {}).get("mean_epoch_seconds"),
         "peak_cuda_mib": summaries.get(name, {}).get("peak_cuda_mib"),
         "inference_ms": report.get("inference_ms")}
        for name, report in reports.items()
    ])

    # F6 各类别的 F1 与困难类召回，额外显示分来源对照。
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name in ("E1", "E2", "E3"):
        report = reports[name]
        classes = report["overall"]["per_class"]
        axes[0].plot(LABELS, [item["f1"] for item in classes], marker="o", label=name)
        sources = report["by_source"]
        axes[1].plot(list(sources), [result["hard_recall"] for result in sources.values()], marker="o", label=name)
    for ax, title in zip(axes, ("各难度档 F1", "分来源困难类召回率")):
        ax.set(title=title, ylim=(0, 1))
        ax.legend()
    save(fig, figures, "F6_class_performance")

    # F7 用相同轮数的配对实验展示增强差异。
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    pair = [reports[name]["overall"] for name in ("E_aug_control", "E_aug")]
    axes[0, 0].bar(["无增强", "选项重排"], [row["macro_f1"] for row in pair])
    axes[0, 0].set(title="增强对照 Macro-F1")
    for ax, field, title in zip(axes.flat[1:], ("parameters", "mean_epoch_seconds", "peak_cuda_mib"),
                                ("参数量", "单轮训练耗时（秒）", "峰值显存（MiB）")):
        available = {name: item[field] for name, item in summaries.items() if item[field] is not None}
        if available:
            ax.bar(list(available), list(available.values()))
            ax.tick_params(axis="x", labelrotation=25)
        else:
            ax.text(0.5, 0.5, "无 CUDA 显存记录", transform=ax.transAxes, ha="center")
        ax.set(title=title)
    save(fig, figures, "F7_augmentation_and_cost")
    print(f"图表已保存到 {figures}")


if __name__ == "__main__":
    main()
