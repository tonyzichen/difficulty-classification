"""REST 和 MCP 共用的判难推理入口。"""

import json
import logging
from time import perf_counter

from starlette.concurrency import run_in_threadpool

from web.schemas import DifficultyRequest, DifficultyResponse


logger = logging.getLogger("difficulty.http")
ERROR_MESSAGES = {
    "INVALID_REQUEST": "请求字段或 JSON 不合法",
    "TOO_MANY_QUESTIONS": "题目数量超出限制",
    "MODEL_UNAVAILABLE": "模型暂不可用",
    "MODEL_BUSY": "模型繁忙，请稍后重试",
    "NO_VALID_QUESTIONS": "没有可处理的纯文本题目",
}


class DifficultyError(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


async def classify_difficulty(state, settings, payload: DifficultyRequest) -> DifficultyResponse:
    started = perf_counter()
    predictor = state.predictor
    version = predictor.model_version if predictor is not None else None
    outcome, skipped, skipped_reasons = "OK", 0, {}
    try:
        if len(payload.questions) > settings.max_questions:
            raise DifficultyError("TOO_MANY_QUESTIONS")
        if not state.ready or predictor is None:
            raise DifficultyError("MODEL_UNAVAILABLE")
        if not state.inference_lock.acquire(blocking=False):
            raise DifficultyError("MODEL_BUSY")
        try:
            prediction = await run_in_threadpool(predictor.classify, payload.questions)
            skipped = prediction.skipped
            skipped_reasons = prediction.skipped_reasons
            response = DifficultyResponse(requestId=payload.requestId, modelVersion=version,
                                          results=prediction.results)
        except Exception:
            raise DifficultyError("MODEL_UNAVAILABLE") from None
        finally:
            state.inference_lock.release()
        if not response.results:
            raise DifficultyError("NO_VALID_QUESTIONS")
        if skipped:
            outcome = "PARTIAL"
        return response
    except DifficultyError as error:
        outcome = error.code
        raise
    finally:
        logger.info(json.dumps({
            "requestId": payload.requestId, "modelVersion": version,
            "questionCount": len(payload.questions), "skippedCount": skipped,
            "skippedReasons": skipped_reasons,
            "milliseconds": round((perf_counter() - started) * 1000, 2), "outcome": outcome,
        }, ensure_ascii=True))
