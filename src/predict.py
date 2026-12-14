"""读取本地模型目录并预测一道题的难度。"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from src.common import get_device, sync
from src.data import QuestionEncoder, question_text
from src.models import build_model


def load_checkpoint(directory, device):
    directory = Path(directory)
    spec = json.loads((directory / "model_config.json").read_text(encoding="utf-8"))
    labels = json.loads((directory / "label_map.json").read_text(encoding="utf-8"))["labels"]
    encoder = QuestionEncoder.load(directory)
    model = build_model(spec)
    model.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True))
    return model.to(device).eval(), encoder, labels, spec


@torch.inference_mode()
def predict(model, encoder, labels, device, text, ques_type=None, options=None):
    sync(device)
    start = perf_counter()
    rendered = question_text(text, ques_type, options)
    tokens, _ = encoder.encode(rendered)
    inputs, mask, _ = encoder.batch([(tokens, 0)])
    scores = model(inputs.to(device), mask.to(device)).float().softmax(dim=1).cpu()[0]
    return {
        "difficulty": labels[int(scores.argmax())],
        "probabilities": dict(zip(labels, scores.tolist())),
        "device": str(device), "milliseconds": (perf_counter() - start) * 1000,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model", choices=["textcnn", "bert", "bert_attention"])
    parser.add_argument("--ques-type")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--text")
    inputs.add_argument("--input-json", type=Path)
    args = parser.parse_args()
    try:
        item = {} if args.input_json is None else json.loads(args.input_json.read_text(encoding="utf-8"))
        if not isinstance(item, dict):
            raise ValueError("输入 JSON 应为包含 text、可选 ques_type 和 options 的对象")
        text = args.text if args.text is not None else item.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("题目文本不能为空")
        device = get_device()
        model, encoder, labels, spec = load_checkpoint(args.checkpoint, device)
        family = spec["family"] + ("_attention" if spec.get("attention") else "")
        if args.model and args.model != family:
            raise ValueError(f"模型目录对应 {family}，与 --model 不一致")
        result = predict(model, encoder, labels, device, text,
                         args.ques_type or item.get("ques_type"), item.get("options"))
    except (OSError, ValueError) as error:
        parser.exit(1, f"预测失败：{error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
