"""加载 checkpoint 并启动 TCP 服务，核对预测一致性并记录 REST 小样本耗时。"""

import argparse
import json
import platform
import secrets
import socket
import sys
import threading
from dataclasses import replace
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, sleep
from zoneinfo import ZoneInfo

import httpx
import uvicorn

from src.predict import predict
from web.app import create_app
from web.config import Settings
from web.inference import LABELS, adapt_options
from web.schemas import QUESTION_TYPES


EXAMPLES = [
    {"stem": "下列哪个数是质数？", "questionType": "SINGLE_CHOICE", "options": [
        {"key": key, "text": value} for key, value in zip("ABCD", ["4", "6", "7", "9"])
    ]},
    {"stem": "计算一元二次方程 x² - 5x + 6 = 0 的两个根。", "questionType": "CALCULATION"},
    {"stem": "判断正误：所有偶数都能被 2 整除。", "questionType": "TRUE_FALSE"},
    {"stem": "解释光合作用的基本过程及其对生态系统的意义。", "questionType": "SHORT_ANSWER"},
]


def verify_mcp(client, headers, partial):
    mcp_headers = {**headers, "Accept": "application/json, text/event-stream"}
    protocol_version = "2025-11-25"

    def rpc(method, params=None, request_id=None):
        message = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        if request_id is not None:
            message["id"] = request_id
        return client.post("/mcp", headers=mcp_headers, json=message)

    assert client.post("/mcp", json={}).status_code == 401
    initialized = rpc("initialize", {
        "protocolVersion": protocol_version, "capabilities": {},
        "clientInfo": {"name": "difficulty-smoke", "version": "1"},
    }, request_id=1)
    assert initialized.status_code == 200
    negotiated = initialized.json()["result"]["protocolVersion"]
    assert negotiated == protocol_version
    mcp_headers["MCP-Protocol-Version"] = negotiated
    assert rpc("notifications/initialized").status_code == 202
    tools = rpc("tools/list", request_id=2).json()["result"]["tools"]
    tool_name = "classify_question_difficulty"
    assert [tool["name"] for tool in tools] == [tool_name]

    single = {"requestId": "mcp-single", "questions": [{"ref": "q-0", **EXAMPLES[0]}]}
    batch = {"requestId": "mcp-batch", "questions": [
        {"ref": f"q-{index}", **example} for index, example in enumerate(EXAMPLES)
    ]}
    for request_id, arguments in enumerate((single, batch, partial), start=3):
        rest = client.post("/v1/question-difficulty", headers=headers, json=arguments)
        mcp = rpc("tools/call", {"name": tool_name, "arguments": arguments}, request_id=request_id)
        assert rest.status_code == mcp.status_code == 200
        result = mcp.json()["result"]
        assert not result.get("isError", False)
        actual, expected = result["structuredContent"], rest.json()
        assert actual["requestId"] == expected["requestId"]
        assert actual["modelVersion"] == expected["modelVersion"]
        assert [(item["ref"], item["difficulty"]) for item in actual["results"]] == [
            (item["ref"], item["difficulty"]) for item in expected["results"]
        ]
        for received, reference in zip(actual["results"], expected["results"]):
            assert abs(received["confidence"] - reference["confidence"]) < 1e-6
    return negotiated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--checkpoint", type=Path, default=Settings.checkpoint)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    settings = replace(Settings(token=secrets.token_urlsafe(32)), device=args.device, checkpoint=args.checkpoint)
    app = create_app(settings)
    server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="error", proxy_headers=False))
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    startup = perf_counter()
    thread.start()
    try:
        while not server.started:
            if not thread.is_alive() or perf_counter() - startup > 60:
                raise RuntimeError("服务未在 60 秒内启动")
            sleep(0.05)
        startup_ms = (perf_counter() - startup) * 1000
        predictor = app.state.predictor
        expected = [predict(predictor.model, predictor.encoder, predictor.labels, predictor.device,
                            example["stem"], QUESTION_TYPES[example["questionType"]],
                            adapt_options(example.get("options"))) for example in EXAMPLES]
        headers = {"Authorization": "Bearer " + settings.token}
        measurements = []
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=60, trust_env=False) as client:
            assert client.get("/health/ready").status_code == 200
            assert client.post("/v1/question-difficulty", json={}).status_code == 401
            assert client.post("/v1/question-difficulty", json={}, headers=headers).status_code == 422
            for kind in ("short", "long_256_tokens"):
                for count in (1, 8, 32):
                    times = []
                    for repeat in range(3):
                        questions = [{**EXAMPLES[index % len(EXAMPLES)], "ref": f"q-{index}"}
                                     for index in range(count)]
                        if kind == "long_256_tokens":
                            questions = [{"ref": f"q-{index}", "questionType": "SHORT_ANSWER",
                                          "stem": "请分析下列条件并说明结论。" + "物体在光滑水平面上受到恒定外力，速度随时间改变。" * 20}
                                         for index in range(count)]
                        request_id = f"smoke-{kind}-{count}-{repeat}"
                        start = perf_counter()
                        response = client.post("/v1/question-difficulty", headers=headers,
                                               json={"requestId": request_id, "questions": questions})
                        times.append(round((perf_counter() - start) * 1000, 2))
                        assert response.status_code == 200, response.text
                        result = response.json()
                        assert result["requestId"] == request_id
                        assert result["modelVersion"] == predictor.model_version
                        assert len(result["results"]) == count
                        for index, item in enumerate(result["results"]):
                            assert item["ref"] == f"q-{index}"
                            assert 0 <= item["confidence"] <= 1
                            if kind == "short":
                                reference = expected[index % len(EXAMPLES)]
                                assert item["difficulty"] == LABELS[reference["difficulty"]]
                                assert abs(item["confidence"] - max(reference["probabilities"].values())) < 1e-4
                    measurements.append({"input": kind, "questions": count, "http_ms": times})
            partial = {
                "requestId": "partial", "questions": [
                    {"ref": "image", "stem": "如图所示的电路中，求电流大小。", "questionType": "CALCULATION"},
                    {"ref": "valid", **EXAMPLES[1]},
                ],
            }
            response = client.post("/v1/question-difficulty", headers=headers, json=partial)
            assert response.status_code == 200
            assert [item["ref"] for item in response.json()["results"]] == ["valid"]
            negotiated = verify_mcp(client, headers, partial) if sys.version_info >= (3, 11) else None
        report = {
            "date": datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat(),
            "platform": platform.platform(), "python": platform.python_version(),
            "device": str(predictor.device), "modelVersion": predictor.model_version,
            "packages": {name: version(name) for name in ("torch", "transformers", "fastapi", "uvicorn", "httpx")},
            "startup_including_warmup_ms": round(startup_ms, 2),
            "checks": ["real_tcp_http", "single_prediction_parity", "batch_prediction_parity",
                       "authentication", "invalid_request", "partial_result"],
            "measurements": measurements,
            "note": "本机顺序请求，每组仅 3 次；不是并发压测或 P95，不代表生产设备耗时。",
        }
        if negotiated is not None:
            report["packages"]["mcp"] = version("mcp")
            report["mcpProtocolVersion"] = negotiated
            report["checks"].extend(["mcp_initialization", "mcp_tool_discovery", "mcp_authentication",
                                     "mcp_rest_payload_parity"])
        output = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        if args.output:
            args.output.write_text(output, encoding="utf-8")
        print(output)
    finally:
        server.should_exit = True
        thread.join(10)
        sock.close()
        if thread.is_alive():
            raise RuntimeError("服务未正常退出")


if __name__ == "__main__":
    main()
