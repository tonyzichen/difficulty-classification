"""按小批量训练模型，在验证集选出最佳权重。"""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from clean import DEFAULT_DATA_DIR, LABELS
from src.common import autocast, environment, get_device, set_seed, sync, write_csv, write_json
from src.data import QuestionDataset, QuestionEncoder, read_split
from src.metrics import macro_f1
from src.models import build_model, load_shared_weights


# ---------------------------------------------------------------- 1. 优化器与验证
def make_optimizer(model, config):
    groups = {}
    for name, parameter in model.named_parameters():
        lr = config["backbone_lr"] if name.startswith("backbone.") else config["head_lr"]
        decay = 0.0 if name == "alpha" or parameter.ndim < 2 else config["weight_decay"]
        if name == "alpha":
            lr = config["alpha_lr"]
        groups.setdefault((lr, decay), []).append(parameter)
    return torch.optim.AdamW([
        {"params": parameters, "lr": lr, "weight_decay": decay}
        for (lr, decay), parameters in groups.items()
    ])


def make_scheduler(optimizer, config, total_steps):
    warmup = int(total_steps * config["warmup"])

    def multiplier(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(total_steps - warmup, 1)
        if config["schedule"] == "linear":
            return 1 - progress
        return (1 + math.cos(math.pi * progress)) / 2

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    actual, predicted = [], []
    total_loss = torch.zeros((), device=device)
    criterion = nn.CrossEntropyLoss(reduction="sum")
    for inputs, mask, labels in loader:
        with autocast(device):
            logits = model(inputs.to(device), mask.to(device))
            total_loss += criterion(logits, labels.to(device))
        predicted.extend(logits.argmax(dim=1).cpu().tolist())
        actual.extend(labels.tolist())
    return total_loss.item() / len(actual), macro_f1(actual, predicted)


# ---------------------------------------------------------------- 2. 单轮训练
def train_epoch(model, loader, optimizer, scheduler, device, accum_steps, *, progress_label=None):
    model.train()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = torch.zeros((), device=device)
    optimizer.zero_grad(set_to_none=True)
    steps = 0
    chunk_size = accum_steps * loader.batch_size
    total_batches = len(loader)
    with tqdm(
        loader, desc=progress_label, unit="批", dynamic_ncols=True, leave=False,
        disable=None if progress_label else True,
    ) as batches:
        for index, (inputs, mask, labels) in enumerate(batches):
            start = (index // accum_steps) * chunk_size
            count = min(chunk_size, len(loader.dataset) - start)
            with autocast(device):
                logits = model(inputs.to(device), mask.to(device))
                loss = criterion(logits, labels.to(device))
            (loss / count).backward()
            total_loss += loss.detach()
            batch = index + 1
            if batch % accum_steps == 0 or batch == total_batches:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                steps += 1
    return total_loss.item() / len(loader.dataset), steps


# ---------------------------------------------------------------- 3. 完整训练与最佳权重
def train(data_dir, run_dir, config, initial_from=None, save_initial=False):
    if min(config["batch_size"], config["accumulation"], config["epochs"]) < 1:
        raise ValueError("批大小、梯度累积和训练轮数必须为正数")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    train_rows = read_split(data_dir, "train")
    valid_rows = read_split(data_dir, "valid")
    seed = config["seed"]
    set_seed(seed)

    spec = config["model"].copy()
    max_length = config["max_length"]
    if initial_from:
        source = torch.load(initial_from, map_location="cpu", weights_only=True)
        encoder = QuestionEncoder.load(Path(initial_from).parent / "best")
        if encoder.max_length != max_length:
            raise ValueError("对照实验须使用同样的编码长度")
        expected = {key: value for key, value in spec.items() if key != "attention"}
        if any(source["spec"].get(key) != value for key, value in expected.items()):
            raise ValueError("对照实验须使用同样的主干模型配置")
        spec = {**source["spec"], "attention": spec["attention"]}
        model = build_model(spec)
        if spec["attention"] and not source["spec"]["attention"]:
            load_shared_weights(model, source["state"])
        else:
            model.load_state_dict(source["state"])
    else:
        model_name = spec.get("model_name")
        encoder = QuestionEncoder.from_training(
            train_rows, spec["family"], max_length, model_name, spec.get("model_revision"),
        )
        spec.update(vocab_size=len(encoder.vocab or {}), pad_id=encoder.pad_id, max_length=max_length)
        model = build_model(spec, use_pretrained=spec["family"] == "bert")
    best = run_dir / "best"
    best.mkdir()
    encoder.save(best)
    write_json(best / "model_config.json", spec)
    write_json(best / "label_map.json", {"labels": list(LABELS)})
    if save_initial:
        torch.save({"spec": spec, "state": model.state_dict()}, run_dir / "initial.pt")

    device = get_device()
    info = environment(device)
    print(f"运行设备：{device}，{info['name']}，精度：{info['precision']}", flush=True)
    write_json(run_dir / "environment.json", info)
    write_json(run_dir / "config.json", config)
    train_set = QuestionDataset(train_rows, encoder, config.get("augmentation", 0.0), seed)
    valid_set = QuestionDataset(valid_rows, encoder)
    batch_size = config["batch_size"]
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, collate_fn=encoder.batch,
                              generator=torch.Generator().manual_seed(seed))
    valid_loader = DataLoader(valid_set, batch_size=batch_size, collate_fn=encoder.batch)
    model.to(device)
    # 重置随机数状态，使新增注意力层初始化不影响两组的批次顺序或 Dropout。
    set_seed(seed)
    optimizer = make_optimizer(model, config)
    accum_steps = config["accumulation"]
    steps_per_epoch = math.ceil(len(train_loader) / accum_steps)
    scheduler = make_scheduler(optimizer, config, steps_per_epoch * config["epochs"])

    history = []
    best_score = -1.0
    best_epoch = updates = 0
    for epoch in range(1, config["epochs"] + 1):
        train_set.epoch = epoch
        epoch_label = f"{run_dir.name} 第 {epoch}/{config['epochs']} 轮"
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        sync(device)
        start = perf_counter()
        train_loss, steps = train_epoch(
            model, train_loader, optimizer, scheduler, device, accum_steps, progress_label=f"{epoch_label} 训练",
        )
        sync(device)
        elapsed = perf_counter() - start
        memory = round(torch.cuda.max_memory_allocated(device) / 2**20, 2) if device.type == "cuda" else None
        valid_loss, score = validate(model, valid_loader, device)
        if not math.isfinite(train_loss) or not math.isfinite(valid_loss):
            raise RuntimeError("损失出现非有限数值")
        updates += steps
        alpha = float(model.alpha.detach().cpu()) if hasattr(model, "alpha") else None
        history.append({
            "epoch": epoch, "train_loss": train_loss, "valid_loss": valid_loss, "valid_macro_f1": score,
            "optimizer_steps": updates, "seconds": elapsed, "peak_cuda_mib": memory, "alpha": alpha,
        })
        write_csv(run_dir / "history.csv", history)
        print(f"{epoch_label}  训练损失 {train_loss:.4f}  "
              f"验证损失 {valid_loss:.4f}  Macro-F1 {score:.4f}  耗时 {elapsed:.1f}s", flush=True)
        if score > best_score:
            best_score, best_epoch = score, epoch
            temporary = best / "model.pt.tmp"
            torch.save(model.state_dict(), temporary)
            temporary.replace(best / "model.pt")
        if config["patience"] and epoch - best_epoch >= config["patience"]:
            break

    eligible = sum(train_set.eligible) if train_set.eligible is not None else 0
    write_json(run_dir / "summary.json", {
        "best_epoch": best_epoch, "valid_macro_f1": best_score, "optimizer_steps": updates,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "training_questions": len(train_set), "validation_questions": len(valid_set),
        "eligible_for_augmentation": eligible,
        "eligible_fraction": eligible / len(train_set), "augmentation_probability": train_set.probability,
        "mean_epoch_seconds": sum(row["seconds"] for row in history) / len(history),
        "peak_cuda_mib": max((r["peak_cuda_mib"] for r in history if r["peak_cuda_mib"] is not None), default=None),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--config", type=Path, required=True, help="单组训练的 JSON 配置")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--initial-from", type=Path, help="配对实验的 initial.pt")
    parser.add_argument("--save-initial", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    train(args.data_dir, args.run_dir, config, args.initial_from, args.save_initial)


if __name__ == "__main__":
    main()
