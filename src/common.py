"""设备选择、计时和实验文件读写。"""

import csv
import json
import platform
import random
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def use_bf16(device):
    if device.type != "cuda" or not torch.cuda.is_bf16_supported():
        return False
    return bool(torch.version.hip) or torch.cuda.get_device_capability(device)[0] >= 8


def autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16(device) else nullcontext()


def environment(device):
    cuda = device.type == "cuda"
    return {
        "device": str(device),
        "name": torch.cuda.get_device_name(device) if cuda else platform.machine(),
        "precision": "bfloat16" if use_bf16(device) else "float32",
        "python": platform.python_version(), "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "transformers": version("transformers"), "scikit_learn": version("scikit-learn"),
        "matplotlib": version("matplotlib"),
        "total_memory_mib": (
            round(torch.cuda.get_device_properties(device).total_memory / 2**20, 1) if cuda else None
        ),
    }


def write_json(path, data):
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                             encoding="utf-8")
        temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
