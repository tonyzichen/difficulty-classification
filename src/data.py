"""读取清洗后的试题，完成分词、截断、增强和批量填充。"""

import json
import random
import re
from pathlib import Path

import torch
from torch.utils.data import Dataset

from clean import CHOICE_HEADER, clean_question, normalized_type, option_pairs, render_text


# ---------------------------------------------------------------- 1. 读取与编码
def read_split(data_dir, split):
    """读取现成划分，保留 JSONL 中的题目顺序和标签。"""
    path = Path(data_dir) / f"{split}.jsonl"
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def question_text(text, ques_type=None, options=None):
    """预测时也使用清洗阶段的题型、题干和选项处理。"""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("题目文本不能为空")
    kind = normalized_type(ques_type)
    parsed_options = option_pairs(options)
    if kind == "未知题型" and (parsed_options or CHOICE_HEADER.search(text)):
        kind = "选择题"
    body, groups = clean_question(text, kind, parsed_options, None, [])
    return render_text(kind, body, groups)


def characters(text):
    # 中文按字切分，连续的英文和数字保留为一个单位。
    return re.findall(r"[A-Za-z]+|[0-9]+|[^\s]", text)


class QuestionEncoder:
    """负责生成模型输入，训练和预测共用长度限制与特殊标记。"""

    def __init__(self, max_length, vocab=None, tokenizer=None):
        if max_length < 4:
            raise ValueError("输入长度至少为 4")
        self.max_length = max_length
        self.vocab = vocab
        self.tokenizer = tokenizer
        self.pad_id = tokenizer.pad_token_id if tokenizer is not None else vocab["[PAD]"]

    @classmethod
    def from_training(cls, rows, family, max_length, model_name=None, revision=None):
        if family == "bert":
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
            return cls(max_length, tokenizer=tokenizer)
        if family != "textcnn":
            raise ValueError(f"未知模型类型：{family}")
        vocab = {"[PAD]": 0, "[UNK]": 1}
        tokens = sorted({token for row in rows for token in characters(row["text"])})
        vocab.update({token: index for index, token in enumerate(tokens, start=len(vocab))})
        return cls(max_length, vocab=vocab)

    def encode(self, text):
        if self.tokenizer is None:
            content = [self.vocab.get(token, self.vocab["[UNK]"]) for token in characters(text)]
            return content[:self.max_length], len(content)

        content = self.tokenizer.encode(text, add_special_tokens=False, verbose=False)
        length = len(content) + 2
        capacity = self.max_length - 2
        if len(content) > capacity:
            tail = self.max_length // 4
            content = content[:capacity - tail] + content[-tail:]
        return [self.tokenizer.cls_token_id, *content, self.tokenizer.sep_token_id], length

    def save(self, directory):
        directory = Path(directory)
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(directory / "tokenizer")
        settings = {"max_length": self.max_length, "vocab": self.vocab}
        (directory / "encoding.json").write_text(
            json.dumps(settings, ensure_ascii=False) + "\n", encoding="utf-8",
        )

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        settings = json.loads((directory / "encoding.json").read_text(encoding="utf-8"))
        tokenizer = None
        if settings["vocab"] is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(directory / "tokenizer", local_files_only=True)
        return cls(settings["max_length"], vocab=settings["vocab"], tokenizer=tokenizer)

    def batch(self, examples):
        tokens, labels = zip(*examples)
        width = max(4, max(map(len, tokens)))  # 至少覆盖 TextCNN 的三个卷积核宽度。
        inputs = torch.full((len(tokens), width), self.pad_id, dtype=torch.long)
        mask = torch.zeros_like(inputs, dtype=torch.bool)
        for index, sequence in enumerate(tokens):
            inputs[index, :len(sequence)] = torch.tensor(sequence, dtype=torch.long)
            mask[index, :len(sequence)] = True
        return inputs, mask, torch.tensor(labels, dtype=torch.long)


# ---------------------------------------------------------------- 2. 选项重排与数据集
ORDER_REFERENCE = re.compile(
    r"以上|以下(?:各项|选项)(?:均|都|全)|上述(?:各项|选项)|"
    r"前[一二三两四五1-5](?:个选项|项)|后[一二三两四五1-5](?:个选项|项)|"
    r"(?:选项|答案|选)\s*[A-HＡ-Ｈ]|[A-HＡ-Ｈ]\s*(?:项|选项)|"
    r"[A-HＡ-Ｈ]\s*(?:、|和|与|或|及|，|,|/|和选项)\s*[A-HＡ-Ｈ]|"
    r"依次|按.{0,6}顺序|第[一二三四五1-5](?:个选项|项)",
)


def can_shuffle(row):
    groups = row["options"]
    if row["ques_type"] != "单选题" or len(groups) != 1 or "[选项]" in row["ques_content"]:
        return False
    labels, options = zip(*groups[0]) if groups[0] else ((), ())
    return (
        2 <= len(options) <= 8
        and list(labels) == [chr(ord("A") + index) for index in range(len(options))]
        and len(set(options)) == len(options)
        and all(options)
        and not any(ORDER_REFERENCE.search(part) for part in [row["ques_content"], *options])
    )


class QuestionDataset(Dataset):
    def __init__(self, rows, encoder, probability=0.0, seed=42):
        self.rows = rows
        self.encoder = encoder
        self.probability = probability
        self.seed = seed
        self.epoch = 0
        self.eligible = [can_shuffle(row) for row in rows] if probability else None
        encoded = [encoder.encode(row["text"]) for row in rows]
        self.tokens = [tokens for tokens, _ in encoded]
        self.lengths = [length for _, length in encoded]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        tokens = self.tokens[index]
        if self.eligible is not None and self.eligible[index]:
            rng = random.Random(f"{self.seed}/{self.epoch}/{index}")
            if rng.random() < self.probability:
                labels, options = zip(*row["options"][0])
                shuffled = list(options)
                rng.shuffle(shuffled)
                if shuffled == list(options):
                    shuffled = shuffled[1:] + shuffled[:1]
                text = render_text(row["ques_type"], row["ques_content"], [list(zip(labels, shuffled))])
                tokens, _ = self.encoder.encode(text)
        return tokens, row["label_id"]
