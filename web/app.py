"""应用工厂、生命周期、资源限制和 HTTP 协议。"""

import hmac
import logging
import sys
from contextlib import AsyncExitStack, asynccontextmanager
from threading import Lock

from fastapi import FastAPI, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBearer
from starlette._utils import get_route_path
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers
from starlette.routing import Route

from web.config import Settings
from web.schemas import DifficultyRequest, DifficultyResponse
from web.service import ERROR_MESSAGES, DifficultyError, classify_difficulty


logger = logging.getLogger("difficulty.http")
ENDPOINT = "/v1/question-difficulty"
MCP_ENDPOINT = "/mcp"
DIFFICULTY_HTTP_STATUS = {
    "TOO_MANY_QUESTIONS": 422,
    "NO_VALID_QUESTIONS": 422,
    "MODEL_BUSY": 429,
    "MODEL_UNAVAILABLE": 503,
}


class RequestGuard:
    """在解析 JSON 之前验证凭据并按实际收到的字节数限制请求体。"""

    def __init__(self, app, settings):
        self.app = app
        self.settings = settings

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = get_route_path(scope)
        is_mcp = path in {MCP_ENDPOINT, MCP_ENDPOINT + "/"}
        if not is_mcp and (path != ENDPOINT or scope["method"] != "POST"):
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
        # MCP 仅面向服务端客户端，拒绝浏览器 Origin，避免跨站请求和 DNS 重绑定。
        if is_mcp and "origin" in headers:
            return await JSONResponse(
                {"code": "INVALID_ORIGIN", "message": "MCP 请求不接受 Origin 头"}, status_code=403,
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

    async def infer(payload):
        return await classify_difficulty(app.state, settings, payload)

    mcp_service = None
    if sys.version_info >= (3, 11):
        from web.mcp_service import DifficultyMCP

        mcp_service = DifficultyMCP(infer, settings)

    @asynccontextmanager
    async def lifespan(app):
        try:
            app.state.predictor = await run_in_threadpool(predictor_factory, settings)
        except Exception:
            # 不把异常原文（可能含路径、题目或凭据）交给服务器日志。
            logger.error("model_startup_failed")
            raise RuntimeError("模型加载或预热失败，请检查本地 checkpoint 和设备配置") from None
        try:
            async with AsyncExitStack() as stack:
                if mcp_service is not None:
                    await stack.enter_async_context(mcp_service.run())
                app.state.ready = True
                logger.info("model_ready model_version=%s", app.state.predictor.model_version)
                yield
        finally:
            app.state.ready = False
            app.state.predictor = None

    app = FastAPI(title="智卷有方难度推理", version="1.0.0", lifespan=lifespan)
    app.state.ready = False
    app.state.predictor = None
    app.state.inference_lock = Lock()
    app.add_middleware(RequestGuard, settings=settings)
    if mcp_service is not None:
        app.router.routes.append(Route(MCP_ENDPOINT, mcp_service))

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, error):
        # FastAPI 默认错误含 input，不能回显题目或答案。
        return JSONResponse({"code": "INVALID_REQUEST", "message": ERROR_MESSAGES["INVALID_REQUEST"]}, status_code=422)

    @app.exception_handler(DifficultyError)
    async def difficulty_error(request, error):
        return JSONResponse({"code": error.code, "message": ERROR_MESSAGES[error.code]},
                            status_code=DIFFICULTY_HTTP_STATUS[error.code],
                            headers={"Retry-After": "1"} if error.code == "MODEL_BUSY" else None)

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
        return await infer(payload)

    return app
