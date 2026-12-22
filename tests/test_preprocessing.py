"""检查更换目录布局、复核题合并和选项重排后的关键约束。"""

import json
import tempfile
import unittest
from pathlib import Path

from transformers import BertTokenizer

from clean import load_data, review_groups, split_samples
from src.data import QuestionDataset, QuestionEncoder, question_text


class CleaningTests(unittest.TestCase):
    def test_layouts_use_the_same_source_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for layout in ("local", "download"):
                base = root / layout
                cjeval = base / "CJEval"
                eduqs = base / "EduQS"
                if layout == "download":
                    cjeval = cjeval / "data" / "CJEval_data"
                    eduqs = eduqs / "val"
                for split in ("train", "valid", "test"):
                    path = cjeval / split / "questions.json"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("{}\n", encoding="utf-8")
                eduqs.mkdir(parents=True)
                (eduqs / "middle_math.jsonl").write_text("{}\n", encoding="utf-8")
                k12 = base / "K12"
                k12.mkdir()
                for split in ("train", "validation", "test"):
                    (k12 / f"{split}.jsonl").write_text("{}\n", encoding="utf-8")
                row = {
                    "subject": "Mathematics", "grade": 9, "difficulty": "Medium-Hard",
                    "question_type": "Calculation", "question_text": "计算一元二次方程的两个根。",
                }
                (k12 / "train.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            local = load_data(root / "local")
            self.assertEqual(local, load_data(root / "download"))
            samples, _, _ = local
            self.assertEqual(len(samples), 1)
            self.assertEqual(samples[0]["label_id"], 2)
            self.assertEqual(samples[0]["difficulty_3class"], "困难")

    def test_reviewed_alias_locks_surviving_group(self):
        rows, audit = [], {}
        for label in range(3):
            for index in range(4):
                sample_id = f"K12/train.jsonl:{label * 4 + index + 1}"
                group_id = f"group-{label}-{index}"
                rows.append({"sample_id": sample_id, "group_id": group_id, "source": "K12",
                             "stage": "初中", "label_id": label, "source_members": [sample_id]})
                audit[sample_id] = {"source": "K12", "status": "kept", "group_id": group_id}
        alias = "K12/test.jsonl:1"
        rows[0]["source_members"].append(alias)
        audit[alias] = {"source": "K12", "status": "merged", "group_id": rows[0]["group_id"],
                        "merged_into": rows[0]["sample_id"]}
        locked, records = review_groups({alias}, rows, audit)
        splits = split_samples(rows, audit, locked)
        self.assertEqual(records[0]["status"], "merged")
        self.assertIn(rows[0]["group_id"], {row["group_id"] for row in splits["train"]})
        self.assertEqual(audit[alias]["split"], "train")


class EncodingTests(unittest.TestCase):
    def test_head_and_tail_leave_two_special_tokens(self):
        content = [str(index) for index in range(300)]
        with tempfile.TemporaryDirectory() as directory:
            vocab = Path(directory) / "vocab.txt"
            vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *content]) + "\n",
                             encoding="utf-8")
            BertTokenizer(vocab_file=str(vocab)).save_pretrained(directory)
            encoder = QuestionEncoder.from_training([], "bert", 256, directory)
            tokens, length = encoder.encode(" ".join(content))
        self.assertEqual(length, 302)
        self.assertEqual(len(tokens), 256)
        self.assertEqual(encoder.tokenizer.convert_ids_to_tokens(tokens),
                         ["[CLS]", *content[:190], *content[-64:], "[SEP]"])

    def test_augmentation_replaces_one_example_without_changing_label(self):
        row = {
            "ques_type": "单选题", "ques_content": "哪个数是质数？", "label_id": 1,
            "options": [[["A", "4"], ["B", "7"], ["C", "9"]]],
        }
        row["text"] = question_text(row["ques_content"], row["ques_type"], {"A": "4", "B": "7", "C": "9"})
        encoder = QuestionEncoder.from_training([row], "textcnn", 256)
        normal = QuestionDataset([row], encoder)
        augmented = QuestionDataset([row], encoder, probability=1)
        self.assertEqual(len(normal), len(augmented))
        self.assertNotEqual(normal[0][0], augmented[0][0])
        self.assertEqual(augmented[0][1], 1)
