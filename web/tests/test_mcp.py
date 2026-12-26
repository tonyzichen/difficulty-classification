"""从 HTTP 层验证 MCP 2025-11-25 协议、推理结果和资源限制。"""

import json
import sys
import threading
import unittest
from dataclasses import replace
from unittest.mock import Mock

from fastapi.testclient import TestClient

from web.app import create_app
from web.inference import BatchPrediction
from web.schemas import DifficultyResponse, DifficultyResult, QUESTION_TYPES
from web.tests.test_service import HEADERS, SETTINGS, FakePredictor, payload


PROTOCOL_VERSION = "2025-11-25"
TOOL_NAME = "classify_question_difficulty"
HTTP_HEADERS = {**HEADERS, "Accept": "application/json, text/event-stream"}
MCP_HEADERS = {**HTTP_HEADERS, "MCP-Protocol-Version": PROTOCOL_VERSION}


@unittest.skipUnless(sys.version_info >= (3, 11), "MCP SDK 需要 Python 3.11+")
class MCPTests(unittest.TestCase):
    def setUp(self):
        self.predictor = FakePredictor()
        self.factory = Mock(return_value=self.predictor)
        self.app = create_app(SETTINGS, self.factory)
        self.client = self.enterContext(TestClient(self.app))

    def rpc(self, method, params=None, *, headers=MCP_HEADERS, request_id=1):
        message = {"jsonrpc": "2.0", "method": method}
        if request_id is not None:
            message["id"] = request_id
        if params is not None:
            message["params"] = params
        return self.client.post("/mcp", json=message, headers=headers)

    def initialize(self):
        response = self.rpc("initialize", {
            "protocolVersion": PROTOCOL_VERSION, "capabilities": {},
            "clientInfo": {"name": "difficulty-test", "version": "1"},
        }, headers=HTTP_HEADERS)
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("mcp-session-id", response.headers)
        result = response.json()["result"]
        self.assertEqual(result["protocolVersion"], PROTOCOL_VERSION)
        self.assertIn("tools", result["capabilities"])
        initialized = self.rpc("notifications/initialized", request_id=None)
        self.assertEqual(initialized.status_code, 202)
        self.assertEqual(initialized.content, b"")

    def call(self, arguments):
        response = self.rpc("tools/call", {"name": TOOL_NAME, "arguments": arguments})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["id"], 1)
        return response.json()["result"]

    def assert_tool_error(self, result, code):
        self.assertTrue(result["isError"])
        self.assertNotIn("structuredContent", result)
        self.assertEqual(json.loads(result["content"][0]["text"])["code"], code)

    def assert_rest_parity(self, arguments):
        rest = self.client.post("/v1/question-difficulty", json=arguments, headers=HEADERS)
        self.assertEqual(rest.status_code, 200, rest.text)
        result = self.call(arguments)
        self.assertFalse(result.get("isError", False))
        self.assertEqual(result["structuredContent"], rest.json())
        self.assertEqual(json.loads(result["content"][0]["text"]), rest.json())
        return result["structuredContent"]

    def test_initialize_and_list_tools(self):
        self.initialize()
        response = self.rpc("tools/list")
        self.assertEqual(response.status_code, 200)
        tool, = response.json()["result"]["tools"]
        self.assertEqual(tool["name"], TOOL_NAME)
        schema = tool["inputSchema"]
        self.assertEqual(schema["required"], ["requestId", "questions"])
        self.assertEqual(schema["properties"]["questions"]["maxItems"], SETTINGS.max_questions)
        question = schema["$defs"]["Question"]
        self.assertEqual(set(question["properties"]), {"ref", "stem", "questionType", "options", "answer"})
        self.assertEqual(set(question["required"]), {"ref", "stem", "questionType"})
        self.assertEqual(question["properties"]["questionType"]["enum"], list(QUESTION_TYPES))
        self.assertEqual(tool["outputSchema"], DifficultyResponse.model_json_schema())

    def test_every_method_requires_credentials(self):
        for method in ("POST", "GET", "DELETE", "OPTIONS"):
            for auth in ([], [("Authorization", "Bearer invalid")], list(HEADERS.items()) * 2):
                with self.subTest(method=method, auth_count=len(auth)):
                    response = self.client.request(method, "/mcp", headers=auth, content=b"invalid JSON")
                    self.assertEqual(response.status_code, 401)
                    self.assertEqual(response.headers["WWW-Authenticate"], "Bearer")
                    self.assertEqual(response.json()["code"], "UNAUTHORIZED")
        self.assertEqual(self.client.post("/mcp/", follow_redirects=False).status_code, 401)
        self.assertEqual(self.client.get("/mcp", headers=MCP_HEADERS).status_code, 405)

    def test_body_limit_counts_actual_bytes_on_mcp(self):
        app = create_app(replace(SETTINGS, max_body_bytes=80), self.factory)
        with TestClient(app) as client:
            response = client.post("/mcp", headers=MCP_HEADERS, json=payload())
            self.assertEqual(response.status_code, 413)
            for method in ("POST", "GET", "DELETE"):
                with self.subTest(method=method):
                    response = client.request(method, "/mcp", headers={**MCP_HEADERS, "Content-Length": "1"},
                                              content=iter([b"a" * 40, b"b" * 41]))
                    self.assertEqual(response.status_code, 413)
                    self.assertEqual(response.json()["code"], "BODY_TOO_LARGE")

    def test_rejects_origin_even_with_credentials(self):
        response = self.rpc("tools/list", headers={**MCP_HEADERS, "Origin": "https://example.invalid"})
        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.json()["code"], "INVALID_ORIGIN")

    def test_single_and_batch_match_rest_with_one_loaded_model(self):
        self.initialize()
        for count in (1, 3):
            with self.subTest(count=count):
                arguments = payload(count)
                arguments["requestId"] = " demo "
                arguments["questions"][0].update(ref=" q-0 ", questionType="SINGLE_CHOICE",
                                                 options={"A": "1", "B": "2"}, answer="B")
                self.predictor.classify = Mock(return_value=BatchPrediction([
                    DifficultyResult(ref=question["ref"], difficulty=difficulty, confidence=0.7 + index / 10)
                    for index, (question, difficulty) in enumerate(zip(arguments["questions"],
                                                                       ["EASY", "MEDIUM", "HARD"]))
                ], 0))
                self.assertEqual(len(self.assert_rest_parity(arguments)["results"]), count)
                self.assertEqual(self.predictor.classify.call_count, 2)
                rest_questions, mcp_questions = [call.args[0] for call in self.predictor.classify.call_args_list]
                self.assertEqual(rest_questions, mcp_questions)
        self.factory.assert_called_once_with(SETTINGS)

    def test_partial_result_matches_rest_and_all_skipped_is_error(self):
        result = DifficultyResult(ref="q-1", difficulty="HARD", confidence=0.85)
        self.predictor.classify = Mock(return_value=BatchPrediction([result], 1, {"figure_reference": 1}))
        self.assertEqual(self.assert_rest_parity(payload(2))["results"], [result.model_dump()])
        self.predictor.classify.return_value = BatchPrediction([], 1, {"figure_reference": 1})
        self.assert_tool_error(self.call(payload()), "NO_VALID_QUESTIONS")

    def test_shared_validation_and_batch_limit(self):
        self.predictor.classify = Mock()
        self.assert_tool_error(self.call(payload(SETTINGS.max_questions + 1)), "TOO_MANY_QUESTIONS")
        duplicate = payload(2)
        duplicate["questions"][1]["ref"] = duplicate["questions"][0]["ref"]
        self.assert_tool_error(self.call(duplicate), "INVALID_REQUEST")
        self.assert_tool_error(self.call({"requestId": "demo", "questions": []}), "INVALID_REQUEST")
        self.predictor.classify.assert_not_called()

    def test_model_failure_and_invalid_requests_are_redacted(self):
        body = payload()
        body["questions"][0].update(stem="private-stem", options=["private-option"], answer="private-answer")
        self.predictor.classify = Mock(side_effect=RuntimeError("private-exception"))
        with self.assertLogs(level="INFO") as logs:
            failure = self.call(body)
            body["questions"][0]["questionType"] = "invalid"
            invalid = self.call(body)
            malformed_rpc = self.client.post("/mcp", headers=MCP_HEADERS,
                                             json={"jsonrpc": "2.0", "method": 42, "params": body})
        self.assert_tool_error(failure, "MODEL_UNAVAILABLE")
        self.assert_tool_error(invalid, "INVALID_REQUEST")
        self.assertEqual(malformed_rpc.status_code, 400)
        exposed = json.dumps([failure, invalid]) + malformed_rpc.text + " ".join(logs.output)
        for private in ("private-stem", "private-option", "private-answer", "private-exception", SETTINGS.token):
            self.assertNotIn(private, exposed)
        self.predictor.classify = FakePredictor().classify
        self.assert_rest_parity(payload())
        self.app.state.ready = False
        self.assert_tool_error(self.call(payload()), "MODEL_UNAVAILABLE")

    def test_rest_inference_blocks_concurrent_mcp_inference(self):
        entered, release = threading.Event(), threading.Event()

        def blocking(questions):
            entered.set()
            if not release.wait(5):
                raise RuntimeError("test did not release")
            return FakePredictor().classify(questions)

        self.predictor.classify = blocking
        responses = []
        thread = threading.Thread(target=lambda: responses.append(self.client.post(
            "/v1/question-difficulty", json=payload(), headers=HEADERS,
        )))
        thread.start()
        try:
            self.assertTrue(entered.wait(5))
            self.assert_tool_error(self.call(payload()), "MODEL_BUSY")
            self.assertEqual(self.client.get("/health/live").status_code, 200)
        finally:
            release.set()
            thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(responses[0].status_code, 200)
        self.assert_rest_parity(payload())


if __name__ == "__main__":
    unittest.main()
