"""在固定的测试集上计算模型指标和传统基线。"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader

from clean import DEFAULT_DATA_DIR
from src.common import autocast, get_device, sync, write_csv
from src.data import QuestionDataset, read_split
from src.metrics import save_evaluation
from src.predict import load_checkpoint


# ---------------------------------------------------------------- 1. 规则与传统基线
def majority(counts):
    return min(counts, key=lambda label: (-counts[label], label))


def run_baselines(data_dir, output_dir):
    train = read_split(data_dir, "train")
    test = read_split(data_dir, "test")
    mode = majority(Counter(row["label_id"] for row in train))
    by_source = defaultdict(Counter)
    for row in train:
        by_source[row["source"]][row["label_id"]] += 1
    source_modes = {source: majority(counts) for source, counts in by_source.items()}
    results = {
        "B0": [mode] * len(test),
        "B1": [source_modes.get(row["source"], mode) for row in test],
    }
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2, max_features=60_000)
    features = vectorizer.fit_transform([row["text"] for row in train])
    classifier = LogisticRegression(max_iter=1000, random_state=42)
    classifier.fit(features, [row["label_id"] for row in train])
    results["B2"] = classifier.predict(vectorizer.transform([row["text"] for row in test])).tolist()
    for name, predictions in results.items():
        metrics = save_evaluation(output_dir / name, test, predictions, {})
        print(f"{name} 测试集 Macro-F1：{metrics['macro_f1']:.4f}", flush=True)


# ---------------------------------------------------------------- 2. 深度模型测试
@torch.inference_mode()
def evaluate_model(data_dir, run_dir, output_dir, batch_size=16):
    checkpoint = run_dir / "best"
    rows = read_split(data_dir, "test")
    device = get_device()
    model, encoder, _, _ = load_checkpoint(checkpoint, device)
    dataset = QuestionDataset(rows, encoder)
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=encoder.batch)
    predictions = []
    for inputs, mask, _ in loader:
        with autocast(device):
            logits = model(inputs.to(device), mask.to(device))
        predictions.extend(logits.argmax(dim=1).cpu().tolist())

    # 批大小为 1，先进行预热，记录编码和前向的平均耗时。
    texts = [row["text"] for row in rows[:20]]

    def one_example(text):
        tokens, _ = encoder.encode(text)
        inputs, mask, _ = encoder.batch([(tokens, 0)])
        return model(inputs.to(device), mask.to(device))

    with autocast(device):
        one_example(texts[0])
        sync(device)
        start = perf_counter()
        for text in texts:
            one_example(text)
        sync(device)
    metrics = save_evaluation(output_dir, rows, predictions, {
        "device": str(device),
        "inference_ms": (perf_counter() - start) * 1000 / len(texts),
    })
    write_csv(output_dir / "lengths.csv", [
        {"tokens": length, "truncated": int(length > encoder.max_length)} for length in dataset.lengths
    ])
    print(f"{run_dir.name} 测试集 Macro-F1：{metrics['macro_f1']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--baselines", action="store_true")
    args = parser.parse_args()
    if args.baselines == (args.run_dir is not None):
        parser.error("请从 --baselines 与 --run-dir 中选择一个")
    if args.baselines:
        run_baselines(args.data_dir, args.output_dir)
    else:
        evaluate_model(args.data_dir, args.run_dir, args.output_dir, args.batch_size)


if __name__ == "__main__":
    main()
