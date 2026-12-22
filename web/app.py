"""应用工厂、生命周期、资源限制和 HTTP 协议。"""

import hmac
import json
import logging
from contextlib import asynccontextmanager
from threading import Lock
from time import perf_counter

from fastapi import FastAPI, HTTPException, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBearer
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers

from web.config import Settings
from web.schemas import DifficultyRequest, DifficultyResponse


logger = logging.getLogger("difficulty.http")
ENDPOINT = "/v1/question-difficulty"


def record_request(payload, version, started, outcome, skipped=0, skipped_reasons=None):
    logger.info(json.dumps({
        "requestId": payload.requestId, "modelVersion": version,
        "questionCount": len(payload.questions), "skippedCount": skipped,
        "skippedReasons": skipped_reasons or {},
        "milliseconds": round((perf_counter() - started) * 1000, 2), "outcome": outcome,
    }, ensure_ascii=True))


class RequestGuard:
    """在解析 JSON 之前验证凭据并按实际收到的字节数限制请求体。"""

    def __init__(self, app, settings):
        self.app = app
        self.settings = settings

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] != ENDPOINT or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        authorization = headers.getlist("authorization")
        expected = ("Bearer " + self.settings.token).encode("ascii")
        if len(authorization) != 1 or not hmac.compare_digest(
            authorization[0].encode("latin-1"), expected,
        ):
            return await JSONResponse(
                {"code": "UNAUTHORIZED", "message": "需要有效 Bearer Token"}, status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )(scope, receive, send)
        # 不依赖 Content-Length，兼容分块传输并防止伪造长度绕过限制。
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > self.settings.max_body_bytes:
                return await JSONResponse(
                    {"code": "BODY_TOO_LARGE", "message": "请求体超出限制"}, status_code=413,
                )(scope, receive, send)
            body.extend(chunk)
            if not message.get("more_body", False):
                break

        delivered = False

        async def buffered_receive():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, buffered_receive, send)


def create_app(settings=None, predictor_factory=None):
    settings = settings or Settings.from_env()
    if predictor_factory is None:
        from web.inference import Predictor

        predictor_factory = Predictor

    @asynccontextmanager
    async def lifespan(app):
        try:
            app.state.predictor = await run_in_threadpool(predictor_factory, settings)
        except Exception:
            # 不把异常原文（可能含路径、题目或凭据）交给服务器日志。
            logger.error("model_startup_failed")
            raise RuntimeError("模型加载或预热失败，请检查本地 checkpoint 和设备配置") from None
        app.state.ready = True
        logger.info("model_ready model_version=%s", app.state.predictor.model_version)
        try:
            yield
        finally:
            app.state.ready = False
            app.state.predictor = None

    app = FastAPI(title="智卷有方难度推理", version="1.0.0", lifespan=lifespan)
    app.state.ready = False
    app.state.predictor = None
    app.state.inference_lock = Lock()
    app.add_middleware(RequestGuard, settings=settings)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, error):
        # FastAPI 默认错误含 input，不能回显题目或答案。
        return JSONResponse({"code": "INVALID_REQUEST", "message": "请求字段或 JSON 不合法"}, status_code=422)

    @app.exception_handler(HTTPException)
    async def http_error(request, error):
        return JSONResponse({"code": error.detail, "message": {
            "TOO_MANY_QUESTIONS": "题目数量超出限制",
            "MODEL_UNAVAILABLE": "模型暂不可用",
            "MODEL_BUSY": "模型繁忙，请稍后重试",
            "NO_VALID_QUESTIONS": "没有可处理的纯文本题目",
        }.get(error.detail, "请求失败")}, status_code=error.status_code, headers=error.headers)

    @app.get("/health/live")
    async def live():
        return {"status": "live"}

    @app.get("/health/ready")
    async def ready():
        if not app.state.ready:
            return JSONResponse({"status": "not_ready"}, status_code=503)
        return {"status": "ready", "modelVersion": app.state.predictor.model_version}

    @app.post(ENDPOINT, response_model=DifficultyResponse,
              dependencies=[Security(HTTPBearer(auto_error=False))], responses={
                  401: {"description": "缺失或无效的 Bearer Token"},
                  413: {"description": "请求体超出字节数限制"},
                  422: {"description": "请求无效或没有可处理题目"},
                  429: {"description": "模型繁忙"},
                  503: {"description": "模型不可用"},
              })
    async def classify(payload: DifficultyRequest):
        started = perf_counter()
        version = app.state.predictor.model_version if app.state.predictor is not None else None
        if len(payload.questions) > settings.max_questions:
            record_request(payload, version, started, "TOO_MANY_QUESTIONS")
            raise HTTPException(422, "TOO_MANY_QUESTIONS")
        if not app.state.ready:
            record_request(payload, version, started, "MODEL_UNAVAILABLE")
            raise HTTPException(503, "MODEL_UNAVAILABLE")
        if not app.state.inference_lock.acquire(blocking=False):
            record_request(payload, version, started, "MODEL_BUSY")
            raise HTTPException(429, "MODEL_BUSY", headers={"Retry-After": "1"})
        outcome, skipped, skipped_reasons = "OK", 0, {}
        try:
            try:
                prediction = await run_in_threadpool(app.state.predictor.classify, payload.questions)
                skipped = prediction.skipped
                skipped_reasons = prediction.skipped_reasons
                if not prediction.results:
                    outcome = "NO_VALID_QUESTIONS"
                    raise HTTPException(422, outcome)
                if skipped:
                    outcome = "PARTIAL"
                return DifficultyResponse(requestId=payload.requestId, modelVersion=version,
                                          results=prediction.results)
            except HTTPException:
                raise
            except Exception:
                outcome = "MODEL_UNAVAILABLE"
                raise HTTPException(503, outcome) from None
        finally:
            app.state.inference_lock.release()
            record_request(payload, version, started, outcome, skipped, skipped_reasons)

    return app
