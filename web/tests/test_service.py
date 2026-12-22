"""协议、资源限制和模型适配测试，不依赖正式 checkpoint。"""

import asyncio
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from fastapi.testclient import TestClient

from src.data import QuestionEncoder, question_text
from web.app import RequestGuard, create_app
from web.config import Settings
from web.inference import BatchPrediction, Predictor, adapt_options, model_version
from web.schemas import DifficultyResult, QUESTION_TYPES, Question


SETTINGS = Settings(token="test-only-secret")
HEADERS = {"Authorization": "Bearer " + SETTINGS.token}


def payload(count=1):
    return {"requestId": "request-1", "questions": [
        {"ref": f"q-{i}", "stem": "计算 1 + 1 的结果。", "questionType": "CALCULATION"}
        for i in range(count)
    ]}


class FakePredictor:
    model_version = "difficulty-test-v1"

    def classify(self, questions):
        return BatchPrediction([
            DifficultyResult(ref=q.ref, difficulty="EASY", confidence=0.75) for q in questions
        ], 0)


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.predictor = FakePredictor()
        self.factory = Mock(return_value=self.predictor)
        self.app = create_app(SETTINGS, self.factory)
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def post(self, body=None, **kwargs):
        return self.client.post("/v1/question-difficulty", json=body or payload(),
                                headers=HEADERS, **kwargs)

    def test_contract_and_model_loaded_once(self):
        for _ in range(2):
            response = self.post(payload(2))
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {
                "requestId": "request-1", "modelVersion": "difficulty-test-v1",
                "results": [{"ref": f"q-{i}", "difficulty": "EASY", "confidence": 0.75}
                            for i in range(2)],
            })
        self.factory.assert_called_once_with(SETTINGS)

    def test_health(self):
        self.assertEqual(self.client.get("/health/live").status_code, 200)
        self.assertEqual(self.client.get("/health/ready").json(), {
            "status": "ready", "modelVersion": "difficulty-test-v1",
        })
        self.app.state.ready = False
        self.assertEqual(self.client.get("/health/ready").status_code, 503)
        self.assertEqual(self.post().status_code, 503)

    def test_auth_precedes_parsing(self):
        for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "Basic abc"}):
            response = self.client.post("/v1/question-difficulty", content="not-json", headers=headers)
            self.assertEqual(response.status_code, 401)
            self.assertEqual(response.headers["www-authenticate"], "Bearer")

    def test_invalid_requests_never_echo_input(self):
        variants = [[], {}, {"requestId": "secret-body", "questions": []}, payload(33)]
        for field, value in (("stem", " "), ("questionType", "OTHER"), ("ref", 1), ("options", 7),
                             ("options", [{"key": "A"}]), ("answer_extra", "secret-body")):
            body = payload()
            body["questions"][0][field] = value
            variants.append(body)
        duplicate = payload(2)
        duplicate["questions"][1]["ref"] = "q-0"
        variants.append(duplicate)
        blank_id = payload()
        blank_id["requestId"] = " "
        variants.append(blank_id)
        for body in variants:
            with self.subTest(body=body):
                response = self.client.post("/v1/question-difficulty", json=body, headers=HEADERS)
                self.assertEqual(response.status_code, 422)
                self.assertNotIn("secret-body", response.text)
                self.assertNotIn("input", response.json())
        self.assertEqual(self.client.post("/v1/question-difficulty", content="{bad",
                                         headers=HEADERS).status_code, 422)

    def test_id_and_ref_are_preserved(self):
        body = payload()
        body["requestId"], body["questions"][0]["ref"] = " request ", " ref "
        response = self.post(body).json()
        self.assertEqual(response["requestId"], " request ")
        self.assertEqual(response["results"][0]["ref"], " ref ")

    def test_partial_and_all_skipped(self):
        result = DifficultyResult(ref="q-1", difficulty="HARD", confidence=0.6)
        self.predictor.classify = Mock(return_value=BatchPrediction([result], 1, {"figure_reference": 1}))
        with self.assertLogs("difficulty.http", level="INFO") as logs:
            response = self.post(payload(2))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["results"], [result.model_dump()])
        self.assertIn('"outcome": "PARTIAL"', logs.output[0])
        self.predictor.classify.return_value = BatchPrediction([], 1)
        self.assertEqual(self.post().status_code, 422)

    def test_runtime_failure_releases_lock_and_hides_details(self):
        self.predictor.classify = Mock(side_effect=RuntimeError("secret question and token"))
        response = self.post()
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("secret", response.text)
        self.predictor.classify = FakePredictor().classify
        self.assertEqual(self.post().status_code, 200)

    def test_concurrent_request_is_rejected_without_blocking_health(self):
        entered, release = threading.Event(), threading.Event()

        def blocking(questions):
            entered.set()
            if not release.wait(5):
                raise RuntimeError("test did not release")
            return FakePredictor().classify(questions)

        self.predictor.classify = blocking
        first = []
        thread = threading.Thread(target=lambda: first.append(self.post()))
        thread.start()
        try:
            self.assertTrue(entered.wait(5))
            response = self.post()
            self.assertEqual(response.status_code, 429)
            self.assertEqual(response.headers["retry-after"], "1")
            self.assertEqual(self.client.get("/health/live").status_code, 200)
        finally:
            release.set()
            thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(first[0].status_code, 200)

    def test_logs_exclude_stem_answer_and_token(self):
        body = payload()
        body["questions"][0].update(stem="private-stem", answer="private-answer")
        with self.assertLogs("difficulty.http", level="INFO") as logs:
            self.post(body)
        output = " ".join(logs.output)
        for secret in ("private-stem", "private-answer", SETTINGS.token):
            self.assertNotIn(secret, output)

    def test_body_limit_with_and_without_content_length(self):
        app = create_app(replace(SETTINGS, max_body_bytes=80), self.factory)
        with TestClient(app) as client:
            response = client.post("/v1/question-difficulty", json=payload(), headers=HEADERS)
            self.assertEqual(response.status_code, 413)
            response = client.post("/v1/question-difficulty", content=iter([b"a" * 40, b"b" * 41]),
                                   headers=HEADERS)
            self.assertEqual(response.status_code, 413)

    def test_startup_failure_is_sanitized(self):
        factory = Mock(side_effect=ValueError("private details"))
        with self.assertRaisesRegex(RuntimeError, "模型加载或预热失败") as caught:
            with TestClient(create_app(SETTINGS, factory)):
                pass
        self.assertNotIn("private details", str(caught.exception))


class GuardTests(unittest.TestCase):
    def test_limit_counts_separate_asgi_chunks_with_forged_length(self):
        called = []

        async def downstream(scope, receive, send):
            called.append(True)

        async def exercise():
            chunks = iter([
                {"type": "http.request", "body": b"123", "more_body": True},
                {"type": "http.request", "body": b"456", "more_body": False},
            ])
            sent = []

            async def receive():
                return next(chunks)

            async def send(message):
                sent.append(message)

            await RequestGuard(downstream, replace(SETTINGS, max_body_bytes=5))({
                "type": "http", "path": "/v1/question-difficulty", "method": "POST",
                "headers": [(b"authorization", b"Bearer test-only-secret"), (b"content-length", b"1")],
            }, receive, send)
            return sent

        sent = asyncio.run(exercise())
        self.assertEqual(sent[0]["status"], 413)
        self.assertEqual(called, [])


class AdapterTests(unittest.TestCase):
    def predictor(self):
        predictor = Predictor.__new__(Predictor)
        predictor.device = torch.device("cpu")
        predictor.labels = ["简单", "中等", "困难"]
        predictor.encoder = QuestionEncoder(256, vocab={"[PAD]": 0, "[UNK]": 1})
        predictor.model = Mock(side_effect=lambda inputs, mask: torch.tensor([
            [5.0 if j == i % 3 else 0.0 for j in range(3)] for i in range(len(inputs))
        ]))
        return predictor

    def test_label_mapping_and_confidence(self):
        questions = [Question(**q) for q in payload(3)["questions"]]
        result = self.predictor().classify(questions)
        self.assertEqual([q.difficulty for q in result.results], ["EASY", "MEDIUM", "HARD"])
        for q in result.results:
            self.assertAlmostEqual(q.confidence, 0.9867033, places=6)

    def test_options_produce_training_equivalent_text(self):
        variants = [
            {"A": "4", "B": "7"}, ["A. 4", "B. 7"],
            [{"key": "A", "text": "4"}, {"key": "B", "text": "7"}],
            [{"content": "4"}, {"content": "7"}],
        ]
        texts = [question_text("下列哪个数是质数？", "单选题", adapt_options(value)) for value in variants]
        self.assertTrue(all(text == texts[0] for text in texts))

    def test_all_eight_types_and_answer_is_not_used(self):
        predictor = self.predictor()
        real_encode = predictor.encoder.encode
        predictor.encoder.encode = Mock(side_effect=real_encode)
        for kind, chinese in QUESTION_TYPES.items():
            options = {"A": "4", "B": "7"} if "CHOICE" in kind else None
            question = Question(ref=kind, stem="计算 1 + 1 的结果。", questionType=kind,
                                options=options, answer="never-feed-this-answer")
            predictor.classify([question])
            text = predictor.encoder.encode.call_args.args[0]
            self.assertIn(f"[题型] {chinese}", text)
            self.assertNotIn("never-feed-this-answer", text)

    def test_unprocessable_items_are_skipped(self):
        predictor = self.predictor()
        questions = [Question(**q) for q in payload(2)["questions"]]
        questions[0].stem = "如图所示的电路中，求电流大小。"
        result = predictor.classify(questions)
        self.assertEqual([q.ref for q in result.results], ["q-1"])
        self.assertEqual(result.skipped, 1)
        self.assertEqual(result.skipped_reasons, {"figure_reference": 1})
        self.assertEqual(predictor.classify(questions[:1]).results, [])

    def test_nan_model_output_is_an_error(self):
        predictor = self.predictor()
        predictor.model.side_effect = None
        predictor.model.return_value = torch.tensor([[float("nan"), 0, 0]])
        with self.assertRaises(RuntimeError):
            predictor.classify([Question(**payload()["questions"][0])])

    def test_version_is_stable_and_changes_with_any_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / name for name in ("model.pt", "model_config.json", "label_map.json", "encoding.json")]
            (root / "tokenizer").mkdir()
            paths.append(root / "tokenizer/vocab.txt")
            for path in paths:
                path.write_bytes(b"initial")
            baseline = model_version(root)
            self.assertEqual(baseline, model_version(root))
            for path in paths:
                path.write_bytes(b"changed")
                self.assertNotEqual(baseline, model_version(root))
                path.write_bytes(b"initial")

    def test_constructor_loads_and_warms_once(self):
        fake = self.predictor()
        with patch("web.inference.load_checkpoint", return_value=(fake.model, fake.encoder, fake.labels, {})) as load:
            with patch("web.inference.model_version", return_value="difficulty-warmup"):
                predictor = Predictor(replace(SETTINGS, device="cpu"))
        load.assert_called_once()
        fake.model.assert_called_once()
        self.assertEqual(predictor.model_version, "difficulty-warmup")


class SettingsTests(unittest.TestCase):
    def test_missing_token_and_invalid_limits_fail(self):
        for changes in ({"token": ""}, {"token": " secret"}, {"token": "bad\nsecret"},
                        {"port": 0}, {"device": "bad"}, {"max_questions": 0}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(SETTINGS, **changes)
        self.assertNotIn(SETTINGS.token, repr(SETTINGS))


if __name__ == "__main__":
    unittest.main()
