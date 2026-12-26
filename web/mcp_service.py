"""通过官方 SDK 提供 Streamable HTTP 判难工具。"""

import json
import logging
from contextlib import asynccontextmanager

from mcp import MCPError, types
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from pydantic import ValidationError
from starlette.responses import JSONResponse

from web.schemas import DifficultyRequest, DifficultyResponse
from web.service import ERROR_MESSAGES, DifficultyError


TOOL_NAME = "classify_question_difficulty"


def tool_error(code):
    content = json.dumps({"code": code, "message": ERROR_MESSAGES[code]}, ensure_ascii=False)
    return types.CallToolResult(is_error=True, content=[types.TextContent(type="text", text=content)])


class DifficultyMCP:
    def __init__(self, classify, settings):
        input_schema = DifficultyRequest.model_json_schema()
        input_schema["properties"]["questions"]["maxItems"] = settings.max_questions
        tool = types.Tool(
            name=TOOL_NAME,
            description="判断一批纯文本题目的难度，只返回可处理题目的结果。",
            input_schema=input_schema,
            output_schema=DifficultyResponse.model_json_schema(),
        )

        async def list_tools(_ctx, _params):
            return types.ListToolsResult(tools=[tool])

        async def call_tool(_ctx, params):
            if params.name != TOOL_NAME:
                raise MCPError(code=types.INVALID_PARAMS, message="Unknown tool")
            try:
                payload = DifficultyRequest.model_validate(params.arguments)
            except ValidationError:
                return tool_error("INVALID_REQUEST")
            try:
                response = await classify(payload)
            except DifficultyError as error:
                return tool_error(error.code)
            # 同时提供 JSON 文本，兼容从 content 读取工具结果的客户端。
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=response.model_dump_json())],
                structured_content=response.model_dump(mode="json"),
            )

        self.server = Server("difficulty-classification", version="1.0.0",
                             on_list_tools=list_tools, on_call_tool=call_tool)
        self.max_body_bytes = settings.max_body_bytes
        self.manager = None
        # SDK 的传输 DEBUG 日志可能包含原始协议校验异常。
        logging.getLogger("mcp.server.streamable_http").setLevel(logging.INFO)

    @asynccontextmanager
    async def run(self):
        manager = StreamableHTTPSessionManager(
            self.server, stateless=True, json_response=True, max_request_body_size=self.max_body_bytes,
        )
        async with manager.run():
            self.manager = manager
            try:
                yield
            finally:
                self.manager = None

    async def __call__(self, scope, receive, send):
        if self.manager is None:
            response = JSONResponse({"code": "MODEL_UNAVAILABLE", "message": ERROR_MESSAGES["MODEL_UNAVAILABLE"]},
                                    status_code=503)
            return await response(scope, receive, send)
        await self.manager.handle_request(scope, receive, send)
