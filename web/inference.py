"""复用训练模型及文本编码，完成服务协议适配。"""

import hashlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import torch

from clean import Excluded
from src.common import get_device, sync
from src.data import question_text
from src.predict import load_checkpoint
from web.schemas import DifficultyResult, QUESTION_TYPES, Question


LABELS = {"简单": "EASY", "中等": "MEDIUM", "困难": "HARD"}


def model_version(directory):
    directory = Path(directory)
    files = [directory / name for name in (
        "model.pt", "model_config.json", "label_map.json", "encoding.json",
    )]
    tokenizer = directory / "tokenizer"
    if tokenizer.is_dir():
        files.extend(path for path in tokenizer.rglob("*") if path.is_file())
    digest = hashlib.sha256()
    for path in sorted(files):
        name = path.relative_to(directory).as_posix().encode("utf-8")
        digest.update(len(name).to_bytes(4, "big"))
        digest.update(name)
        digest.update(path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return "difficulty-" + digest.hexdigest()


def adapt_options(options):
    if not isinstance(options, list):
        return options
    return [
        (item.get("key", chr(65 + index)), item.get("text", item.get("content", "")))
        if isinstance(item, dict) else item
        for index, item in enumerate(options)
    ]


@dataclass
class BatchPrediction:
    results: list[DifficultyResult]
    skipped: int
    skipped_reasons: dict[str, int] = field(default_factory=dict)


class Predictor:
    def __init__(self, settings):
        self.device = get_device() if settings.device == "auto" else torch.device(settings.device)
        self.model, self.encoder, self.labels, _ = load_checkpoint(settings.checkpoint, self.device)
        if len(self.labels) != 3 or set(self.labels) != set(LABELS):
            raise ValueError("checkpoint 必须包含简单、中等、困难三个标签")
        self.model_version = model_version(settings.checkpoint)
        # 预热真实预处理、编码、前向与设备同步路径。
        self.classify([Question(ref="warmup", stem="计算 1 + 1 的结果。", questionType="CALCULATION")])

    @torch.inference_mode()
    def classify(self, questions):
        encoded, refs = [], []
        skipped_reasons = Counter()
        for question in questions:
            try:
                rendered = question_text(question.stem, QUESTION_TYPES[question.questionType],
                                         adapt_options(question.options))
            except Excluded as error:
                skipped_reasons[error.reason] += 1
                continue
            tokens, _ = self.encoder.encode(rendered)
            encoded.append((tokens, 0))
            refs.append(question.ref)
        if not encoded:
            return BatchPrediction([], len(questions), dict(skipped_reasons))
        inputs, mask, _ = self.encoder.batch(encoded)
        scores = self.model(inputs.to(self.device), mask.to(self.device)).float().softmax(dim=1).cpu()
        if scores.shape != (len(refs), len(self.labels)) or not torch.isfinite(scores).all():
            raise RuntimeError("非法模型输出")
        results = []
        for ref, probabilities in zip(refs, scores):
            label = int(probabilities.argmax())
            results.append(DifficultyResult(ref=ref, difficulty=LABELS[self.labels[label]],
                                            confidence=float(probabilities[label])))
        sync(self.device)
        return BatchPrediction(results, len(questions) - len(results), dict(skipped_reasons))
