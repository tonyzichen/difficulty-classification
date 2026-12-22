#!/usr/bin/env python3
"""清洗本地试题快照。使用 Python 3.10+ 标准库。"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from html import unescape
import json
import math
from pathlib import Path
import random
import re
from statistics import median
from tempfile import TemporaryDirectory
import unicodedata


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = ROOT / "data"
VERSION = 4
SEED = 42
LABELS = ("简单", "中等", "困难")
SPLIT_RATIOS = {"train": 0.8, "valid": 0.1, "test": 0.1}
NEAR_THRESHOLD = 0.85
SOURCES = {
    "CJEval": "https://github.com/SmileWHC/CJEval",
    "EduQS": "https://huggingface.co/datasets/chaosY/EduQS",
    "K12": "https://huggingface.co/datasets/lfaviate/China-K12-STEM-10K-CoT-Reasoning",
}
LABEL_IDS = {
    "CJEval": {"容易": 0, "较易": 0, "一般": 1, "较难": 2, "困难": 2},
    "EduQS": {"basic": 0, "easy": 0, "medium": 1, "hard": 2, "challenging": 2},
    "K12": {"easy": 0, "medium": 1, "medium-hard": 2, "hard": 2},
}
QUESTION_TYPES = {
    "单项选择": "单选题", "单项选择题": "单选题", "词汇选择题": "单选题",
    "阅读单选": "阅读单选题", "阅读判断": "阅读判断题", "多项选择题": "多选题",
    "现代文阅读": "阅读题", "multiple-choice": "单选题", "multiple-select": "多选题",
    "multiple-response": "多选题", "calculation": "计算题",
    "fill-in-the-blank": "填空题", "experiment": "实验题", "scientific inquiry": "探究题",
    "comprehensive": "综合题", "drawing": "作图题", "deduction": "推断题",
    "short answer": "简答题", "flowchart": "流程题", "science reading": "阅读题",
}
KNOWN_TYPES = set(QUESTION_TYPES.values()) | {
    "选择题", "判断题", "解答题", "诗歌鉴赏", "非选择题", "填空与简答", "证明题", "匹配题",
    "阅读理解", "有机推断题", "原理综合题", "工业流程题", "实验探究题", "双空题",
}
CHOICE_TYPES = {"选择题", "单选题", "多选题", "阅读单选题"}
SUBJECTS = {
    "mathematics": "数学", "math": "数学", "physics": "物理", "chemistry": "化学",
    "biology": "生物", "geography": "地理", "history": "历史",
}
CONTENT_FIELDS = (
    "题目", "title", "材料", "阅读材料", "段落", "material", "passage",
    "题干", "题目内容", "ques_content", "question_text", "question_info", "stem", "content",
    "问题", "小问", "questions", "subquestions",
)
OPTION_FIELDS = ("选项", "options")
IMAGE_FIELDS = ("question_images", "question_image", "images", "image", "图片", "题面图片")
ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"))
IMAGE_EMBED = re.compile(
    r"<\s*(?:img|picture|svg)\b|!\[[^\]]*\]\s*[\[(]|\\includegraphics\b|"
    r"\bdata:image/|\bimage\s*:\s*https?://|"
    r"\]\(\s*<?[^\s<>]+\.(?:png|jpe?g|gif|webp|svg|bmp|tiff?)(?=[>?)#\s])", re.I
)
IMAGE_PATH = re.compile(
    r"(?:https?://|(?:\.{1,2}[/\\])?(?:[\w.-]+[/\\])+)"
    r"[^\s<>\x22\x27，。；、]*?\.(?:png|jpe?g|gif|webp|svg|bmp|tiff?)(?=\b)", re.I
)
FIGURE = re.compile(
    r"(?:如|参见|见|根据|依据|结合|由|据|读|观察|看)\s*(?:下|上|左|右|所给|所示|以下|下面|下列|题)?\s*图"
    r"(?!像|形|表)|(?:下|上|左|右)图(?!像)|图(?:中|示位置|示装置|示电路)"
    r"|(?:下列|下面|以下)(?:[一二三四五六七八九十两\d]+(?:幅|张|个|种))?"
    r"(?:幅|张)?图(?:中|片|形中)|(?:图|图示)\s*[甲乙丙丁](?![级类])"
    r"|图\s*[1-9１-９]\s*(?:中|所示|可知|是|为)"
)
TEXT_TABLE = re.compile(
    r"<table\b|(?:^|\n)[^\n]*\|[^\n]+\n[^\n]*\|"
    r"|(?:主要成分|成分).{0,18}(?:[:：]|（mg/L）).{0,200}(?:用法|适应症|钠|钙|注意事项)"
    r"|(?:成分).{0,40}(?:作用及用途|药品说明)|声波速度.{0,90}\d+(?:\.\d+)?\s*\n[^\n]*\d",
    re.I | re.S,
)
MISSING_MATERIAL = re.compile(r"(?:\[|【|（|\()(?:材料|文章|图表|题干)?\s*(?:略|缺失|省略)\s*(?:\]|】|）|\))")
MATERIAL_REFERENCE = re.compile(
    r"(?:阅读|根据|结合|依据)(?:上文|上述材料|所给材料|图表|材料[一二三1-3])"
    r"|阅读(?:以下|下列|下文|下面(?:的)?)(?:材料|文章|文段)?[，,]\s*(?:回答|完成)"
)
READING_INTRO = re.compile(r"^(?:阅读|请阅读|通读|仔细阅读)[^。！？\n]{0,65}[。！？：:]\s*")
QUESTION_PREFIX = r"(?:题目(?:内容|要求|描述)?|试题内容|问题(?:内容|描述))\s*[:：]"
SUBQUESTION = re.compile(
    rf"(?:^|\n)\s*[（(]\d{{1,2}}[）)]\s*(?=[^\s，。、])"
    rf"|[（(]\d{{1,2}}[）)]\s*(?={QUESTION_PREFIX}|请(?:问|写出|分析|说明|计算|回答|判断)|求(?:证|出))"
)
ANNOTATION_NAME = r"(?:参考答案|正确答案|标准答案|答案(?:解析)?|(?:句意|试题|参考)?解析|题目难度|难度(?:系数|等级)?)"
ANNOTATION = re.compile(rf"(?:【{ANNOTATION_NAME}】\s*[:：]?|{ANNOTATION_NAME}\s*[:：])")
CHOICE_HEADER = re.compile(
    r"(?:备选项|备选答案|供选答案|选择(?:你的)?答案|选项)\s*[:：]\s*"
)
OPTION_MARKER = re.compile(
    r"(?<![A-Za-z\\])([A-ZＡ-Ｚ])[．、）]|(?<![A-Za-z0-9_\\])([A-ZＡ-Ｚ])[.:：)]"
)
TABLE_OPTION_HEADER = re.compile(r"选项[\s|]*(?:实验目的|实验操作|物质|操作|选项内容|做法)")
TABLE_OPTION_MARKER = re.compile(r"(?m)^\s*([A-ZＡ-Ｚ])(?=\s*\|)|(?<![A-Za-z\\])([A-D])(?=[\u4e00-\u9fff])")
OPTION_START = re.compile(r"^\s*([A-Za-zＡ-Ｚａ-ｚ])\s*[.．、:：)）]\s*")
BLOCK_HTML = re.compile(r"</?(?:p|div|tr|li|ul|ol|table|thead|tbody|h[1-6])\b[^>]*>|<br\s*/?>", re.I)
INLINE_HTML = re.compile(
    r"</?(?:a|b|bk|bold|c|code|del|em|font|i|mark|r|s|small|span|strong|t|u|underline|underlined|dot|dotted)\b[^>]*>",
    re.I,
)
FORMULA_OR_SPACE = re.compile(r"\$\$.*?\$\$|\$[^$\n]*\$|\\\(.*?\\\)|\\\[.*?\\\]", re.S)
NUMBERS = re.compile(r"[0-9０-９]+(?:[.．][0-9０-９]+)?")
AUDIT_FIELDS = (
    "sample_id", "source", "source_file", "source_line", "source_split", "source_id",
    "subject", "stage", "grade", "raw_difficulty", "status", "reason", "detail", "warnings",
    "merged_into", "group_id", "split",
)
PAIR_FIELDS = (
    "kind", "left_id", "right_id", "left_sha256", "right_sha256", "similarity",
    "same_question", "action", "left_raw_difficulty", "right_raw_difficulty",
    "left_label_id", "right_label_id",
)
SPLIT_FIELDS = ("sample_id", "group_id", "split", "content_sha256")
REVIEW_FIELDS = (
    "sample_id", "source_id", "subject", "stage", "raw_difficulty", "difficulty_score",
    "label_id", "text", "review_conclusion",
)


class Excluded(ValueError):
    def __init__(self, reason, detail=""):
        super().__init__(detail or reason)
        self.reason = reason
        self.detail = detail


def dump_json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def scalar(value):
    return str(value).strip() if isinstance(value, (str, int, float)) else ""


def decoded(text):
    return unicodedata.normalize("NFC", unescape(text)).translate(ZERO_WIDTH)


def normalize_text(text):
    """保留公式、题面行和表格单元格边界。"""
    text = decoded(text).replace("\r\n", "\n").replace("\r", "\n")
    for tag, prefix in (("sup", "^"), ("sub", "_")):
        text = re.sub(
            rf"<{tag}\b[^>]*>(.*?)</{tag}\s*>",
            lambda match: prefix + "{" + match[1] + "}", text, flags=re.I | re.S,
        )
    for tags, mark in (("dotted|dot", "加点"), ("u|underline|underlined", "划线")):
        text = re.sub(rf"</(?:{tags})>\s*<(?:{tags})>", "", text, flags=re.I)
        text = re.sub(
            rf"<(?:{tags})>(.*?)</(?:{tags})>",
            lambda match: f"〔{mark}〕{match[1]}〔/{mark}〕" if re.search(r"\w", match[1]) else match[1],
            text, flags=re.I | re.S,
        )
    text = BLOCK_HTML.sub("\n", text)
    text = re.sub(r"</t[dh]>\s*<t[dh]\b[^>]*>", " | ", text, flags=re.I)
    text = re.sub(r"</?t[dh]\b[^>]*>", "", text, flags=re.I)
    text = INLINE_HTML.sub("", text)
    lines = [re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line)


def same_spacing(text):
    # 文本中的换行和多余空白可以忽略，公式内部原样参与比较。
    parts = []
    start = 0
    for match in FORMULA_OR_SPACE.finditer(text):
        parts.append(re.sub(r"\s+", " ", text[start:match.start()]))
        parts.append(match[0])
        start = match.end()
    parts.append(re.sub(r"\s+", " ", text[start:]))
    return "".join(parts).strip()


def normalized_type(value):
    value = scalar(value).casefold()
    if value in QUESTION_TYPES:
        return QUESTION_TYPES[value]
    if value in KNOWN_TYPES:
        return value
    # K12 有些题型字段还带卷面分值和作答说明。
    match = re.match(r"^\(?（?\s*(?:[一二三四五六七八九十]+[、．.]\s*)?([^（(:：。，,]+)", value)
    prefix = match[1].strip() if match else ""
    return QUESTION_TYPES.get(prefix, prefix if prefix in KNOWN_TYPES else "未知题型")


def image_reference(text):
    if IMAGE_EMBED.search(text):
        return True
    for match in IMAGE_PATH.finditer(text):
        # CJEval 信息技术题的文件路径可以是文字选项的一部分。
        if not re.search(r"文件(?:路径|名|夹)|完整路径|存放路径", text) or match[0].startswith("http"):
            return True
    return False


def has_images(obj):
    flag = obj.get("has_image")
    return flag is True or scalar(flag).lower() in {"true", "1", "yes"} or any(
        obj.get(key) for key in IMAGE_FIELDS
    )


def extract_parts(value):
    """只递归读取题面字段，同时检查嵌套材料和小问的图片标记。"""
    if isinstance(value, str):
        return decoded(value), "", ""
    if isinstance(value, list):
        text, material = [], []
        for index, part in enumerate(value, 1):
            body, passage, choices = extract_parts(part)
            if body:
                text.append(f"（{index}）{body}")
            if passage:
                material.append(passage)
            if choices:
                text.append(f"选项：{choices}")
        return "\n".join(text), "\n".join(material), ""
    if not isinstance(value, dict):
        return "", "", ""
    if has_images(value):
        raise Excluded("question_image_metadata")

    text, material = [], []
    for field in CONTENT_FIELDS:
        if field not in value:
            continue
        entry = value[field]
        if field == "段落" and isinstance(entry, list) and all(isinstance(item, str) for item in entry):
            entry = "\n".join(entry)
        body, passage, embedded = extract_parts(entry)
        if body and body not in text:
            text.append(body)
        if embedded:
            text.append(f"选项：{embedded}")
        if field in {"材料", "阅读材料", "段落", "material", "passage"}:
            material.append(body)
        elif passage:
            material.append(passage)
    options = []
    for field in OPTION_FIELDS:
        if value.get(field):
            options.extend(f"{label}. {body}" for label, body in option_pairs(value[field]))
    return "\n".join(text), "\n".join(filter(None, material)), "\n".join(options)


def option_pairs(value):
    if value is None or value == [] or value == {}:
        return []
    if isinstance(value, dict):
        entries = list(value.items())
    elif isinstance(value, list) and len(value) <= 26:
        entries = []
        for index, option in enumerate(value):
            if isinstance(option, (list, tuple)) and len(option) == 2:
                entries.append(tuple(option))
                continue
            body = scalar(option)
            marker = OPTION_START.match(body)
            entries.append((marker[1], body[marker.end():]) if marker else (chr(65 + index), option))
    else:
        raise Excluded("unrecognized_options")
    pairs = []
    for label, option in entries:
        label = unicodedata.normalize("NFKC", scalar(label)).upper()
        if not re.fullmatch(r"[A-Z]", label):
            raise Excluded("unrecognized_options", f"invalid option label {label}")
        if isinstance(option, dict):
            body, _, embedded = extract_parts(option)
            if embedded:
                raise Excluded("unrecognized_options")
        else:
            body = decoded(scalar(option))
        if image_reference(body):
            raise Excluded("question_image_inline")
        marker = OPTION_START.match(body)
        if marker and unicodedata.normalize("NFKC", marker[1]).upper() == label:
            body = body[marker.end():]
        pairs.append((label, body))
    return pairs


def strip_annotations(text):
    hits = []
    for match in ANNOTATION.finditer(text):
        prefix = text[:match.start()]
        if not prefix.strip() or prefix.endswith(("\n", " ", "\t", "。", "？", "?", "；", "！", ")")):
            hits.append(match)
        elif match[0].startswith(("【", "正确答案", "参考答案", "标准答案", "题目难度", "难度系数")):
            hits.append(match)
    if not hits:
        return text, False

    start = hits[0].start()
    tail = text[hits[0].end():]
    if not text[:start].strip() or re.search(
        rf"{QUESTION_PREFIX}|\n\s*(?:判断分析题|改正错误题|请回答|[（(]\d+[）)])", tail
    ):
        raise Excluded("ambiguous_inline_annotation")
    return text[:start].rstrip(), True


def inline_options(text):
    """识别正文中的选项块，回传每块前后的文本边界。"""
    headers = list(CHOICE_HEADER.finditer(text))
    if headers:
        spans = [(head.start(), head.end(), headers[index + 1].start() if index + 1 < len(headers) else len(text))
                 for index, head in enumerate(headers)]
    else:
        spans = [(None, 0, len(text))]
    blocks = []
    for header, start, end in spans:
        formula_spans = [(match.start(), match.end()) for match in FORMULA_OR_SPACE.finditer(text, start, end)]
        matches = [match for match in OPTION_MARKER.finditer(text, start, end)
                   if not any(left <= match.start() < right for left, right in formula_spans)]
        if header is None:
            first = next((index for index, marker in enumerate(matches)
                          if unicodedata.normalize("NFKC", marker[0][0]) == "A"), None)
            if first is None:
                continue
            matches = matches[first:]
        if not matches:
            if header is not None:
                raise Excluded("missing_options")
            continue

        # 小问可在同一行以“(2) 题目内容”起头，或独立换行。
        boundary = SUBQUESTION.search(text, matches[0].end(), end)
        if boundary:
            end = boundary.start()
            matches = [marker for marker in matches if marker.start() < end]
        options = []
        for index, marker in enumerate(matches):
            label = unicodedata.normalize("NFKC", marker[0][0])
            choice_end = matches[index + 1].start() if index + 1 < len(matches) else end
            options.append((label, text[marker.end():choice_end].strip()))
        if header is not None or len(options) >= 2:
            blocks.append((header if header is not None else matches[0].start(), end, options))
    return blocks


def table_options(body):
    """有明确选项列时也识别表格行中的标签。表头留在题面中。"""
    header = TABLE_OPTION_HEADER.search(body)
    if not header:
        return []
    formula_spans = [(match.start(), match.end()) for match in FORMULA_OR_SPACE.finditer(body, header.end())]
    options = []
    for match in TABLE_OPTION_MARKER.finditer(body, header.end()):
        if any(left <= match.start() < right for left, right in formula_spans):
            continue
        label = unicodedata.normalize("NFKC", match[1] or match[2])
        if label == chr(65 + len(options)):
            options.append((label, match.start(), match.end()))
    if len(options) < 2 or ("\n" not in body[options[0][1]:] and len(options) != 4):
        return []
    choices = []
    for index, (label, _, start) in enumerate(options):
        end = options[index + 1][1] if index + 1 < len(options) else len(body)
        choices.append((label, body[start:end].strip(" |\n")))
    return [(options[0][1], len(body), choices)]


def merge_options(*groups):
    merged = {}
    for group in groups:
        for label, body in group:
            value = normalize_text(body)
            if label in merged and value and merged[label] and same_spacing(merged[label]) != same_spacing(value):
                raise Excluded("conflicting_option_text", label)
            if label not in merged or value:
                merged[label] = value
    return sorted(merged.items())


def option_text(options):
    return " ".join(f"{label}. {body}" for label, body in options)


def render_text(ques_type, ques_content, options=()):
    """由已清洗字段生成统一输入。多组内嵌选项按原题位置渲染。"""
    text = f"[题型] {ques_type} [题目] {ques_content}"
    if options and "[选项]" not in ques_content:
        text += " " + " ".join(f"[选项] {option_text(group)}" for group in options)
    return text


def answer_labels(answer):
    value = unicodedata.normalize("NFKC", scalar(answer))
    value = re.sub(r"^(?:答[案为]?\s*[:：]?|故选|选)\s*", "", value)
    value = value.rstrip(".。．")
    if not re.fullmatch(r"[A-Z](?:[\s、,，/]*[A-Z])*", value):
        return set()
    if value in {"T", "F"}:
        return set()
    return set(re.findall(r"[A-Z]", value))


def validate_options(groups, answer, text, warnings, question_count):
    if not groups:
        raise Excluded("missing_options")
    if question_count and len(groups) < question_count:
        raise Excluded("incomplete_options", "missing option block for a subquestion")
    minimum = re.search(r"([二三四五六七八九2-9])\s*(?:个|项)\s*(?:备选项|选项)|给出(?:的)?([二三四五六七八九2-9])\s*个", text)
    required = 2
    if minimum:
        number = minimum[1] or minimum[2]
        required = int(number) if number.isascii() else "一二三四五六七八九".index(number) + 1

    answers = answer if isinstance(answer, list) else [answer]
    for index, group in enumerate(groups):
        labels = [label for label, _ in group]
        if (len(labels) < required or labels != list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(labels)])
                or any(not value or re.fullmatch(r"[_…⋯.。\s]+", value) for _, value in group)):
            raise Excluded("incomplete_options", ",".join(labels))
        if len(groups) == len(answers):
            expected = answer_labels(answers[index])
        elif len(groups) == 1:
            expected = set().union(*(answer_labels(value) for value in answers))
        else:
            expected = set()
        if not expected.issubset(labels):
            raise Excluded("answer_option_missing", ",".join(sorted(expected - set(labels))))
    if any(len(group) < 4 for group in groups):
        warnings.append("fewer_than_four_options")


def clean_question(body, ques_type, options, answer, warnings):
    # 在去除 HTML 之前筛图，尾注边界中的换行标签也参与判断。
    body, removed = strip_annotations(re.sub(r"<br\s*/?>|</p>", "\n", body, flags=re.I))
    if removed:
        warnings.append("inline_annotation_removed")
    if image_reference(body):
        raise Excluded("question_image_inline")
    body = normalize_text(body)
    body = re.sub(rf"^{QUESTION_PREFIX}\s*", "", body)
    if not re.search(r"[\w\d]", body):
        raise Excluded("empty_question")
    context = "\n".join([body, *(value for _, value in options)])
    if FIGURE.search(context):
        if not TEXT_TABLE.search(context) or re.search(
            r"(?:如图|见图|图中).{0,18}(?:电路|装置|位置|示意图|方向|模型|几何图|地图|结构图)",
            context,
        ):
            raise Excluded("figure_reference")
        warnings.append("figure_reference_with_text_data")
    if MISSING_MATERIAL.search(body) or (len(body) < 100 and MATERIAL_REFERENCE.search(body)):
        raise Excluded("missing_material")

    blocks = inline_options(body) if ques_type in CHOICE_TYPES or options or CHOICE_HEADER.search(body) else []
    if not blocks and ques_type in CHOICE_TYPES:
        blocks = table_options(body)
    embedded = False
    if not blocks:
        groups = [merge_options(options)] if options else []
    elif len(blocks) == 1 and blocks[0][1] == len(body):
        start, _, inline = blocks[0]
        if not body[:start].strip():
            raise Excluded("empty_question")
        body = body[:start].rstrip()
        groups = [merge_options(inline, options)]
    else:
        if len(blocks) > 1 and options:
            standalone = dict(merge_options(options))
            if not any(all(dict(inline).get(label) == value for label, value in standalone.items())
                       for _, _, inline in blocks):
                raise Excluded("ambiguous_option_assignment")
        parts, groups = [], []
        cursor = 0
        for start, end, inline in blocks:
            group = merge_options(inline, options) if len(blocks) == 1 else merge_options(inline)
            parts.extend([body[cursor:start].rstrip(), f"[选项] {option_text(group)}"])
            groups.append(group)
            cursor = end
        parts.append(body[cursor:])
        body = "\n".join(part.strip() for part in parts if part.strip())
        embedded = True

    if ques_type in CHOICE_TYPES:
        subquestions = {match[0].strip().split()[0] for match in SUBQUESTION.finditer(body)}
        count = len(subquestions) if ques_type == "阅读单选题" or embedded else 0
        validate_options(groups, answer, body, warnings, count)
    elif groups and any(not value for group in groups for _, value in group):
        raise Excluded("incomplete_options")
    if len(body) > 2400:
        warnings.append("long_question")
    return body, groups


def source_files(root):
    cjeval = root / "CJEval"
    upstream = cjeval / "data" / "CJEval_data"
    base = upstream if upstream.is_dir() else cjeval
    for split in ("train", "valid", "test"):
        files = sorted((base / split).glob("*.json"))
        if not files:
            raise ValueError(f"缺少 CJEval 划分文件 {base / split}")
        for path in files:
            yield "CJEval", split, path, path.relative_to(base).as_posix()

    eduqs = root / "EduQS"
    files = sorted((eduqs / "val").glob("*.jsonl")) or sorted(eduqs.glob("*.jsonl"))
    if not files:
        raise ValueError(f"缺少 EduQS JSONL 文件 {eduqs}")
    for path in files:
        yield "EduQS", "val", path, path.name

    for split in ("train", "validation", "test"):
        path = root / "K12" / f"{split}.jsonl"
        if not path.is_file():
            raise ValueError(f"缺少 K12 划分文件 {path}")
        yield "K12", split, path, path.name


def source_metadata(row, source, file):
    subject = scalar(row.get("subject"))
    grade = None
    stage = ""
    warnings = []
    if source == "CJEval":
        raw_type, raw_label = row.get("ques_type"), row.get("ques_difficulty")
        raw_content, answer = row.get("ques_content"), row.get("ques_answer")
        if subject.startswith(("初中", "高中")):
            stage, subject = subject[:2], subject[2:].strip(" -_")
    elif source == "EduQS":
        raw_type, raw_label = row.get("type"), row.get("difficulty")
        raw_content, answer = row.get("question_info"), row.get("answer")
        filename_stage = Path(file).stem.split("_", 1)[0]
        declared_stage = row.get("grade")
        stages = {"middle": "初中", "high": "高中"}
        declared_stage = scalar(declared_stage)
        stage = stages.get(filename_stage, stages.get(declared_stage, ""))
        if filename_stage in stages and declared_stage and declared_stage != filename_stage:
            warnings.append("grade_filename_conflict")
    else:
        raw_type, raw_label = row.get("question_type"), row.get("difficulty")
        raw_content, answer = row.get("question_text"), row.get("answer")
        grade_value = scalar(row.get("grade"))
        if re.fullmatch(r"(?:[7-9]|1[0-2])", grade_value):
            grade = int(grade_value)
            stage = "初中" if grade <= 9 else "高中"

    score = row.get("difficulty_score")
    if type(score) not in (int, float) or (isinstance(score, float) and not math.isfinite(score)):
        score = None
    return {
        "source_id": scalar(row.get("question_id") or row.get("id") or row.get("ques_id")),
        "subject": SUBJECTS.get(subject.casefold(), subject) or "未知学科",
        "stage": stage, "grade": grade, "raw_difficulty": scalar(raw_label),
        "difficulty_score": score, "warnings": warnings,
    }, raw_type, raw_content, answer


def material_keys(body, material, ques_type):
    keys = set()
    if material:
        normalized = same_spacing(normalize_text(material))
        if len(normalized) >= 60:
            keys.add(normalized)
    intro = READING_INTRO.match(body)
    if intro or ques_type in {"阅读题", "阅读单选题", "阅读理解", "阅读判断题", "诗歌鉴赏"}:
        passage = body[intro.end():] if intro else body
        boundary = SUBQUESTION.search(passage)
        if boundary and boundary.start() >= 60:
            keys.add(same_spacing(passage[:boundary.start()]))
        # 题目可能各自截取同一篇文章，长而一致的起始正文也能标识共享材料。
        prefix = same_spacing(passage)[:140]
        if len(prefix) == 140 and re.search(r"[。！？.!?]", prefix[:100]):
            keys.add(prefix)
    return sorted(keys)


def load_data(root):
    samples, audit, raw_files = [], {}, []
    for source, split, path, relative in source_files(root):
        digest, count = sha256(), 0
        with path.open("rb") as stream:
            for count, line in enumerate(stream, 1):
                digest.update(line)
                sample_id = f"{source}/{relative}:{count}"
                location = {
                    "sample_id": sample_id, "source": source, "source_file": relative,
                    "source_line": count, "source_split": split,
                }
                entry = {**location, "status": "excluded", "warnings": []}
                audit[sample_id] = entry
                try:
                    try:
                        row = json.loads(line.decode("utf-8-sig" if count == 1 else "utf-8"))
                    except (ValueError, RecursionError) as exc:
                        raise Excluded("invalid_json", str(exc)) from exc
                    if not isinstance(row, dict):
                        raise Excluded("not_json_object")
                    meta, raw_type, raw_content, answer = source_metadata(row, source, relative)
                    entry.update(meta)
                    if has_images(row):
                        raise Excluded("question_image_metadata")
                    body, material, nested_options = extract_parts(raw_content)
                    if nested_options:
                        body += "\n选项：" + nested_options
                    ques_type = normalized_type(raw_type)
                    options = option_pairs(row.get("options"))
                    if ques_type == "未知题型" and (options or CHOICE_HEADER.search(body)):
                        ques_type = "选择题"
                    body, options = clean_question(body, ques_type, options, answer, meta["warnings"])
                    label_id = LABEL_IDS[source].get(meta["raw_difficulty"].casefold())
                    if label_id is None:
                        raise Excluded("unknown_difficulty")
                    canonical = dump_json([
                        same_spacing(body),
                        [[(label, same_spacing(value)) for label, value in group] for group in options],
                    ])
                    samples.append({
                        **location, **meta, "ques_type": ques_type, "ques_content": body, "options": options,
                        "text": render_text(ques_type, body, options),
                        "difficulty_3class": LABELS[label_id], "label_id": label_id,
                        "content_sha256": sha256(canonical.encode("utf-8")).hexdigest(),
                        "_material": material_keys(body, material, ques_type),
                    })
                    entry.update(status="kept")
                except Excluded as exc:
                    entry.update(reason=exc.reason, detail=exc.detail)
        raw_files.append({
            "source": source, "file": relative, "source_split": split,
            "lines": count, "sha256": digest.hexdigest(),
        })
    return samples, audit, raw_files


class Groups:
    def __init__(self, size):
        self.parents = list(range(size))

    def find(self, index):
        while index != self.parents[index]:
            self.parents[index] = self.parents[self.parents[index]]
            index = self.parents[index]
        return index

    def join(self, left, right):
        left, right = sorted((self.find(left), self.find(right)))
        self.parents[right] = left

    def members(self):
        groups = defaultdict(list)
        for index in range(len(self.parents)):
            groups[self.find(index)].append(index)
        return groups.values()


def decision_key(left, right):
    return tuple(sorted((left, right)))


def read_decisions(path):
    decisions = {}
    if path is None:
        return decisions
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"kind", "left_id", "right_id", "same_question"}.issubset(rows.fieldnames or []):
            raise ValueError("复核 CSV 必须包含 kind、left_id、right_id 和 same_question")
        for row in rows:
            if row["kind"] != "near":
                continue
            choice = (row["same_question"] or "").strip().lower()
            if choice in {"", "pending"}:
                continue
            left, right = row["left_id"], row["right_id"]
            if choice not in {"yes", "no"} or not left or not right or left == right:
                raise ValueError(f"复核 CSV 第 {rows.line_num} 行的题号或 same_question 无效")
            key = decision_key(left, right)
            if key in decisions and decisions[key] != choice:
                raise ValueError(f"复核 CSV 中存在互相矛盾的决定 {key}")
            decisions[key] = choice
    return decisions


def comparison_text(sample):
    text = sample["ques_content"]
    if "[选项]" not in text:
        text += " ".join(option_text(group) for group in sample["options"])
    return re.sub(r"\s+", "", text).lower()


def near_pairs(texts):
    """用稀有三元组前缀索引召回，再计算完整三元组集合的 Jaccard 相似度。"""
    grams = [{text[i:i + 3] for i in range(len(text) - 2)} for text in texts]
    frequencies = Counter(gram for group in grams for gram in group)
    postings = defaultdict(list)
    for right, query in enumerate(grams):
        if not query:
            continue
        prefix_length = len(query) - math.ceil(NEAR_THRESHOLD * len(query) - 1e-9) + 1
        prefix = sorted(query, key=lambda gram: (frequencies[gram], gram))[:prefix_length]
        candidates = {left for gram in prefix for left in postings[gram]}
        for left in sorted(candidates):
            other = grams[left]
            if min(len(other), len(query)) < NEAR_THRESHOLD * max(len(other), len(query)):
                continue
            common = len(query & other)
            score = common / (len(other) + len(query) - common)
            if score >= NEAR_THRESHOLD:
                yield left, right, score
        for gram in prefix:
            postings[gram].append(right)


def duplicate_groups(samples, audit, decisions):
    # 同题合并与防止跨划分的题组分别维护。
    identical, related = Groups(len(samples)), Groups(len(samples))
    report = []
    by_hash, by_material, by_variant = {}, {}, {}

    def pair(kind, left, right, score, decision, action):
        a, b = samples[left], samples[right]
        report.append({
            "kind": kind, "left_id": a["sample_id"], "right_id": b["sample_id"],
            "left_sha256": a["content_sha256"], "right_sha256": b["content_sha256"],
            "similarity": score, "same_question": decision, "action": action,
            "left_raw_difficulty": a["raw_difficulty"], "right_raw_difficulty": b["raw_difficulty"],
            "left_label_id": a["label_id"], "right_label_id": b["label_id"],
        })

    texts = [comparison_text(sample) for sample in samples]
    for index, (sample, text) in enumerate(zip(samples, texts)):
        first = by_hash.setdefault(sample["content_sha256"], index)
        if first != index:
            identical.join(first, index)
            related.join(first, index)
            pair("exact", first, index, 1.0, "yes", "")
        for material in sample["_material"]:
            first = by_material.setdefault(material, index)
            if first != index and related.find(first) != related.find(index):
                related.join(first, index)
                pair("shared_material", first, index, "", "", "group_only")
        # 换数模板需有足够的题面信息，以免按通用问法归组。
        stem = re.sub(r"\s+", "", sample["ques_content"])
        if len(stem) >= 38 and len(set(re.findall(r"[\u4e00-\u9fff]", stem))) >= 12 and NUMBERS.search(stem):
            template = NUMBERS.sub("#", text)
            first = by_variant.setdefault(template, index)
            if first != index and text != texts[first] and related.find(first) != related.find(index):
                related.join(first, index)
                pair("variant", first, index, "", "", "group_only")

    seen_decisions = set()
    for left, right, score in near_pairs(texts):
        if samples[left]["content_sha256"] == samples[right]["content_sha256"]:
            continue
        key = decision_key(samples[left]["sample_id"], samples[right]["sample_id"])
        choice = decisions.get(key, "pending")
        if key in decisions:
            seen_decisions.add(key)
        if choice != "no":
            related.join(left, right)
        if choice == "yes":
            identical.join(left, right)
        action = {"yes": "", "no": "separate_questions", "pending": "group_only"}[choice]
        pair("near", left, right, round(score, 6), choice, action)

    unused = decisions.keys() - seen_decisions
    if unused:
        raise ValueError(f"有 {len(unused)} 条复核决定与本次候选不匹配，例如 {min(unused)}")

    id_to_index = {sample["sample_id"]: i for i, sample in enumerate(samples)}
    # 禁止通过其它 yes 决定把已确认不同的题间接合并。
    for (left, right), choice in decisions.items():
        if choice == "no" and identical.find(id_to_index[left]) == identical.find(id_to_index[right]):
            raise ValueError(f"近重复复核决定相互冲突 {left} / {right}")

    kept = []
    for members in identical.members():
        variants = [samples[index] for index in members]
        if len({sample["label_id"] for sample in variants}) > 1:
            for sample in variants:
                audit[sample["sample_id"]].update(status="pending", reason="difficulty_conflict")
            continue
        winner = min(variants, key=lambda row: (-len(row["text"]), len(row["warnings"]), row["sample_id"]))
        winner["source_members"] = sorted(row["sample_id"] for row in variants)
        kept.append(winner)
        for sample in variants:
            if sample is not winner:
                audit[sample["sample_id"]].update(
                    status="merged", reason="duplicate", merged_into=winner["sample_id"],
                )

    group_names = {
        related.find(members[0]): min(samples[index]["sample_id"] for index in members)
        for members in related.members()
    }
    for sample in samples:
        key = sample["sample_id"]
        sample["group_id"] = group_names[related.find(id_to_index[key])]
        audit[key]["group_id"] = sample["group_id"]
    for row in report:
        if row["same_question"] == "yes":
            row["action"] = "difficulty_conflict" if audit[row["left_id"]]["status"] == "pending" else "merge"
    return kept, report


def read_review_ids(path):
    if path is None:
        return set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"sample_id", "review_conclusion"}.issubset(rows.fieldnames or []):
            raise ValueError("标签复核 CSV 必须包含 sample_id 和 review_conclusion")
        reviewed = set()
        for row in rows:
            sample_id = (row["sample_id"] or "").strip()
            if not sample_id or not (row["review_conclusion"] or "").strip():
                raise ValueError(f"标签复核 CSV 第 {rows.line_num} 行缺少题号或复核结论")
            if sample_id in reviewed:
                raise ValueError(f"标签复核 CSV 有重复题号：{sample_id}")
            reviewed.add(sample_id)
    if not reviewed:
        raise ValueError("标签复核 CSV 没有已复核的题目")
    return reviewed


def review_groups(reviewed, samples, audit):
    kept_groups = {sample["group_id"] for sample in samples}
    locked, records = set(), []
    for sample_id in sorted(reviewed):
        entry = audit.get(sample_id)
        if entry is None or entry["source"] != "K12":
            raise ValueError(f"标签复核题号无法对应 K12 原始记录：{sample_id}")
        group_id = entry.get("group_id")
        if group_id in kept_groups:
            locked.add(group_id)
        records.append({
            "sample_id": sample_id, "group_id": group_id, "status": entry["status"],
            "reason": entry.get("reason"), "merged_into": entry.get("merged_into"),
        })
    return locked, records


def split_samples(samples, audit, locked_groups=()):
    groups = defaultdict(list)
    for sample in samples:
        groups[sample["group_id"]].append(sample)
    profiles = {}
    covered_by = defaultdict(set)
    totals = Counter()
    for group_id, members in groups.items():
        profile = Counter()
        for sample in members:
            label = sample["label_id"]
            profile.update([("total",), ("label", label), ("coverage", label, sample["source"], sample["stage"])])
            covered_by[label].add(group_id)
        profiles[group_id] = profile
        totals.update(profile)
    if any(len(covered_by[label]) < len(SPLIT_RATIOS) for label in range(len(LABELS))):
        raise ValueError("无法在保留题组完整性的前提下让三个划分均覆盖三级标签")

    rng = random.Random(SEED)
    order = sorted(groups)
    rng.shuffle(order)
    tie_breaker = {group_id: index for index, group_id in enumerate(order)}
    assigned = set()
    split_counts = {split: Counter() for split in SPLIT_RATIOS}
    splits = {split: [] for split in SPLIT_RATIOS}

    def place(group_id, split):
        assigned.add(group_id)
        split_counts[split].update(profiles[group_id])
        for sample in groups[group_id]:
            sample["split"] = split
            splits[split].append(sample)
            entry = audit[sample["sample_id"]]
            entry["split"] = split
            for alias in sample["source_members"]:
                audit[alias]["split"] = split

    def reserve_labels():
        # 先保留稀有标签的小题组，为划分覆盖留出容量。
        for label in sorted(covered_by, key=lambda key: (len(covered_by[key]), key)):
            for split in SPLIT_RATIOS:
                if split_counts[split]["label", label]:
                    continue
                available = covered_by[label] - assigned
                if not available:
                    raise ValueError(f"无法为 {split} 分配 {LABELS[label]} 题组")
                group_id = min(available, key=lambda key: (len(groups[key]), tie_breaker[key]))
                place(group_id, split)

    for group_id in sorted(locked_groups):
        place(group_id, "train")
    reserve_labels()
    weights = {"total": 4, "label": 4, "coverage": 1}

    def assignment_cost(split, profile):
        ratio = SPLIT_RATIOS[split]
        cost = 0
        for key, size in profile.items():
            target = totals[key] * ratio
            remaining = split_counts[split][key] - target
            cost += weights[key[0]] * size * (2 * remaining + size) / max(target, 1)
        return cost

    for group_id in sorted(order, key=lambda key: -len(groups[key])):
        if group_id not in assigned:
            place(group_id, min(SPLIT_RATIOS, key=lambda split: assignment_cost(split, profiles[group_id])))
    for members in splits.values():
        members.sort(key=lambda sample: sample["sample_id"])
    return splits


def length_statistics(lengths):
    return {"min": min(lengths), "median": median(lengths), "max": max(lengths)} if lengths else {}


def quality_report(samples, audit, splits, duplicates):
    statuses = Counter(entry["status"] for entry in audit.values())
    if statuses["kept"] != sum(len(rows) for rows in splits.values()):
        raise ValueError("审计保留记录与划分样本数不一致")
    by_source = {}
    for source in SOURCES:
        rows = [entry for entry in audit.values() if entry["source"] == source]
        metadata_images = sum(row.get("reason") == "question_image_metadata" for row in rows)
        inline_images = sum(row.get("reason") == "question_image_inline" for row in rows)
        by_source[source] = {
            "raw_count": len(rows),
            "status_counts": dict(Counter(row["status"] for row in rows)),
            "reasons": dict(Counter(row["reason"] for row in rows if row.get("reason"))),
            "warnings": dict(Counter(warning for row in rows for warning in row["warnings"])),
            "after_image_metadata": len(rows) - metadata_images,
            "after_explicit_images": len(rows) - metadata_images - inline_images,
        }
    k12_review = defaultdict(list)
    for sample in samples:
        if sample["source"] == "K12" and sample["difficulty_score"] is not None:
            k12_review[sample["subject"], sample["raw_difficulty"].casefold()].append(sample["difficulty_score"])
    k12_scores = defaultdict(dict)
    score_order = ("hard", "medium-hard", "medium", "easy")
    score_order_issues = []
    for (subject, raw_difficulty), scores in sorted(k12_review.items()):
        k12_scores[subject][raw_difficulty] = {
            "count": len(scores), "min": min(scores), "median": median(scores), "max": max(scores),
        }
    for subject, levels in sorted(k12_scores.items()):
        present = [level for level in score_order if level in levels]
        for hard, easy in zip(present, present[1:]):
            if levels[hard]["median"] > levels[easy]["median"]:
                score_order_issues.append({"subject": subject, "harder": hard, "easier": easy})
    return {
        "raw_count": len(audit), "status_counts": dict(statuses), "by_source": by_source,
        "warnings": dict(Counter(warning for row in audit.values() for warning in row["warnings"])),
        "option_exclusions": dict(Counter(
            row["reason"] for row in audit.values() if "option" in row.get("reason", "")
        )),
        "splits": {
            split: {
                "count": len(rows),
                "groups": len({row["group_id"] for row in rows}),
                "label_counts": dict(Counter(row["difficulty_3class"] for row in rows)),
                "source_counts": dict(Counter(row["source"] for row in rows)),
                "stage_counts": dict(Counter(row["stage"] or "未知学段" for row in rows)),
                "content_chars": length_statistics([len(row["ques_content"]) for row in rows]),
                "input_chars": length_statistics([len(row["text"]) for row in rows]),
            }
            for split, rows in splits.items()
        },
        "duplicate_pairs": dict(Counter(row["kind"] for row in duplicates)),
        "pending_near_pairs": sum(row["same_question"] == "pending" for row in duplicates),
        "k12_score_by_subject_and_raw_difficulty": dict(k12_scores),
        "k12_score_order_issues": score_order_issues,
    }


def label_review(train):
    buckets = defaultdict(list)
    for sample in train:
        raw_difficulty = sample["raw_difficulty"].casefold()
        if sample["source"] == "K12" and raw_difficulty in {"medium", "medium-hard", "hard"}:
            buckets[sample["subject"], raw_difficulty].append(sample)
    review = []
    for _, rows in sorted(buckets.items()):
        rows.sort(key=lambda row: (
            row["difficulty_score"] is None, row["difficulty_score"] or 0, row["sample_id"],
        ))
        count = min(8, len(rows))
        # 均匀抽取分数排序后的边界和内部样本。
        indexes = [round(i * (len(rows) - 1) / max(count - 1, 1)) for i in range(count)]
        review.extend(rows[index] for index in indexes)
    return review


def verify_splits(splits, locked_groups=()):
    if set(locked_groups) - {row["group_id"] for row in splits["train"]}:
        raise ValueError("存在未分到训练集的复核题组")
    seen = {key: set() for key in ("sample_id", "content_sha256", "group_id")}
    for split, rows in splits.items():
        if {row["label_id"] for row in rows} != set(range(len(LABELS))):
            raise ValueError(f"{split} 缺少难度等级")
        for key in seen:
            values = {row[key] for row in rows}
            if values & seen[key] or (key != "group_id" and len(values) != len(rows)):
                raise ValueError(f"{split} 存在重复的 {key}")
            seen[key].update(values)
        for row in rows:
            label_id = LABEL_IDS[row["source"]].get(row["raw_difficulty"].casefold())
            if label_id != row["label_id"]:
                raise ValueError(f"难度映射不一致 {row['sample_id']}")
            if row["text"] != render_text(row["ques_type"], row["ques_content"], row["options"]):
                raise ValueError(f"题面渲染不一致 {row['sample_id']}")


def file_stats(path):
    digest = sha256()
    lines = 0
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            lines += 1
    return {"sha256": digest.hexdigest(), "lines": lines}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            if "warnings" in fields:
                row = {**row, "warnings": "|".join(row["warnings"])}
            writer.writerow(row)


def write_outputs(output_dir, raw_files, audit, duplicates, splits, quality, provenance):
    counts = {split: len(rows) for split, rows in splits.items()}
    artifact_rows = {
        "row_audit.csv": len(audit), "duplicate_report.csv": len(duplicates),
        "split_manifest.csv": sum(counts.values()), "data_quality.json": 1,
    }
    review = label_review(splits["train"])
    artifact_rows["label_review.csv"] = len(review)
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".clean-", dir=output_dir) as directory:
        staging = Path(directory)
        for split, rows in splits.items():
            filename = f"{split}.jsonl"
            artifact_rows[filename] = len(rows)
            with (staging / filename).open("w", encoding="utf-8", newline="\n") as stream:
                for row in rows:
                    stream.write(dump_json({key: value for key, value in row.items() if key != "_material"}) + "\n")
        write_csv(staging / "row_audit.csv", AUDIT_FIELDS, audit.values())
        write_csv(staging / "duplicate_report.csv", PAIR_FIELDS, duplicates)
        write_csv(staging / "split_manifest.csv", SPLIT_FIELDS,
                  (row for rows in splits.values() for row in rows))
        write_csv(staging / "label_review.csv", REVIEW_FIELDS, review)
        write_json(staging / "data_quality.json", quality)
        artifacts = {
            name: {**file_stats(staging / name), "records": count}
            for name, count in sorted(artifact_rows.items())
        }
        manifest = {
            "version": VERSION,
            "cleaning_version": VERSION,
            "sources": provenance["sources"],
            "raw_files": raw_files,
            "preprocessing": {
                "version": VERSION, "unknown_subject": "未知学科", "unknown_question_type": "未知题型",
                "length_warning_chars": 2400, "input_format": "question_type_and_text",
            },
            "label_map": {
                "version": VERSION, "labels": list(LABELS),
                "raw_to_level3": {key: LABELS[value] for key, value in LABEL_IDS["CJEval"].items()},
                "label2id": {label: index for index, label in enumerate(LABELS)},
                "id2label": {index: label for index, label in enumerate(LABELS)},
            },
            "source_label_map": {
                source: {key: LABELS[value] for key, value in mapping.items()}
                for source, mapping in LABEL_IDS.items()
            },
            "review": provenance["review"],
            "seed": SEED, "target_split_ratios": SPLIT_RATIOS, "split_counts": counts,
            "split_ratios": {split: count / sum(counts.values()) for split, count in counts.items()},
            "split_sha256": {split: artifacts[f"{split}.jsonl"]["sha256"] for split in splits},
            "near_threshold": NEAR_THRESHOLD, "duplicate_decisions_sha256": provenance["duplicate_decisions_sha256"],
            "artifacts": artifacts,
        }
        write_json(staging / "manifest.json", manifest)

        # 产物全部生成后再发布，最后更新校验清单。
        for name in [*artifacts, "manifest.json"]:
            if (output_dir / name).is_dir():
                raise ValueError(f"产物路径已被目录占用 {output_dir / name}")
        for name in [*artifacts, "manifest.json"]:
            (staging / name).replace(output_dir / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT / "source", help="包含三个来源目录的本地路径")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATA_DIR, help="产物目录，默认项目下的 data/")
    parser.add_argument("--duplicate-decisions", type=Path, help="已填入复核决定的 duplicate_report.csv 副本")
    parser.add_argument("--review-decisions", type=Path, help="独立保存的 K12 标签复核结论 CSV")
    parser.add_argument("--source-revisions", type=Path, help="记录三个数据源完整提交哈希的 JSON")
    args = parser.parse_args()

    try:
        source_dir = args.source_dir.resolve()
        output_dir = args.output_dir.resolve()
        if output_dir == source_dir or source_dir in output_dir.parents:
            raise ValueError("产物目录须位于原始快照目录之外")
        revisions = {}
        if args.source_revisions:
            revisions = json.loads(args.source_revisions.read_text(encoding="utf-8"))
            if not isinstance(revisions, dict) or revisions.keys() != SOURCES.keys() or any(
                not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", revision)
                for revision in revisions.values()
            ):
                raise ValueError("数据源版本 JSON 须填写三个来源的完整 40 位提交哈希")
        if args.review_decisions and args.review_decisions.resolve() == (output_dir / "label_review.csv").resolve():
            raise ValueError("请把标签复核输入另存，避免被新候选表覆盖")
        decisions = read_decisions(args.duplicate_decisions)
        reviewed = read_review_ids(args.review_decisions)
        samples, audit, raw_files = load_data(source_dir)
        kept, duplicates = duplicate_groups(samples, audit, decisions)
        locked, review_records = review_groups(reviewed, kept, audit)
        splits = split_samples(kept, audit, locked)
        verify_splits(splits, locked)
        quality = quality_report(samples, audit, splits, duplicates)
        provenance = {
            "sources": {source: {"url": url, "revision": revisions.get(source)}
                        for source, url in SOURCES.items()},
            "duplicate_decisions_sha256": (
                file_stats(args.duplicate_decisions)["sha256"] if args.duplicate_decisions else None
            ),
            "review": {
                "sha256": file_stats(args.review_decisions)["sha256"] if args.review_decisions else None,
                "locked_group_ids": sorted(locked),
                "records": review_records,
            },
        }
        write_outputs(output_dir, raw_files, audit, duplicates, splits, quality, provenance)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"清洗失败：{exc}\n")
    print(f"原始记录 {len(audit):,} 条，保留 {len(kept):,} 条。")
    print("  ".join(f"{split}: {len(rows):,}" for split, rows in splits.items()))
    print(f"产物目录 {output_dir}")


if __name__ == "__main__":
    main()
