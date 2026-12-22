"""计算三级难度指标，保存整体和分来源结果。"""

import math
from collections import defaultdict

from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score, precision_recall_fscore_support

from clean import LABELS
from src.common import write_csv, write_json


def classification_metrics(actual, predicted):
    labels = list(range(len(LABELS)))
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=labels, zero_division=0,
    )
    distances = [abs(int(a) - int(b)) for a, b in zip(actual, predicted)]
    # 真实与预测全为同一档时，加权 Kappa 的分母为零。
    kappa = cohen_kappa_score(actual, predicted, labels=labels, weights="quadratic") if (
        len(set(actual) | set(predicted)) > 1
    ) else float("nan")
    return {
        "count": len(actual),
        "accuracy": distances.count(0) / len(actual),
        "macro_f1": float(f1.mean()),
        "mae": sum(distances) / len(actual),
        "qwk": float(kappa) if math.isfinite(kappa) else None,
        "two_level_error_rate": distances.count(2) / len(actual),
        "hard_recall": float(recall[2]),
        "per_class": [
            {"label": name, "precision": float(precision[i]), "recall": float(recall[i]),
             "f1": float(f1[i]), "support": int(support[i])}
            for i, name in enumerate(LABELS)
        ],
        "confusion": confusion_matrix(actual, predicted, labels=labels).tolist(),
    }


def macro_f1(actual, predicted):
    return float(f1_score(actual, predicted, labels=[0, 1, 2], average="macro", zero_division=0))


def save_evaluation(directory, rows, predicted, details):
    directory.mkdir(parents=True, exist_ok=True)
    actual = [row["label_id"] for row in rows]
    by_source = defaultdict(lambda: ([], []))
    for row, label, prediction in zip(rows, actual, predicted, strict=True):
        sources_actual, sources_predicted = by_source[row["source"]]
        sources_actual.append(label)
        sources_predicted.append(prediction)
    overall = classification_metrics(actual, predicted)
    sources = {source: classification_metrics(*values) for source, values in sorted(by_source.items())}
    write_json(directory / "metrics.json", {"overall": overall, "by_source": sources, **details})
    write_csv(directory / "predictions.csv", [
        {"sample_id": row["sample_id"], "source": row["source"], "true_id": label,
         "predicted_id": int(prediction)}
        for row, label, prediction in zip(rows, actual, predicted, strict=True)
    ])
    write_csv(directory / "by_source.csv", [
        {"source": name, **{key: value for key, value in metrics.items()
                            if key not in {"per_class", "confusion"}}}
        for name, metrics in sources.items()
    ])
    return overall
