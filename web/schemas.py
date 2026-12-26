"""与智卷有方第 3.2 节约定一致的请求、响应。"""

from typing import Annotated, Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator, model_validator


QUESTION_TYPES = {
    "SINGLE_CHOICE": "单选题",
    "MULTIPLE_CHOICE": "多选题",
    "TRUE_FALSE": "判断题",
    "FILL_BLANK": "填空题",
    "SHORT_ANSWER": "简答题",
    "CALCULATION": "计算题",
    "ESSAY": "解答题",
    "CODE": "解答题",
}
Identifier = Annotated[StrictStr, Field(min_length=1, max_length=128)]
Difficulty = Literal["EASY", "MEDIUM", "HARD"]


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ref: Identifier
    stem: Annotated[StrictStr, Field(min_length=1)]
    questionType: Annotated[StrictStr, Field(json_schema_extra={"enum": list(QUESTION_TYPES)})]
    options: Optional[Union[dict[str, StrictStr], list[Union[StrictStr, dict[str, StrictStr]]]]] = None
    answer: Any = None

    @field_validator("ref", "stem")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("字段不能为空")
        return value

    @field_validator("questionType")
    @classmethod
    def known_type(cls, value):
        if value not in QUESTION_TYPES:
            raise ValueError("不支持的题型")
        return value

    @field_validator("options")
    @classmethod
    def option_objects(cls, value):
        if isinstance(value, list):
            for item in value:
                if isinstance(item, dict) and (
                    not set(item) <= {"key", "text", "content"}
                    or not ("text" in item or "content" in item)
                ):
                    raise ValueError("选项对象须包含 text 或 content")
        return value


class DifficultyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requestId: Identifier
    questions: Annotated[list[Question], Field(min_length=1)]

    @field_validator("requestId")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("requestId 不能为空")
        return value

    @model_validator(mode="after")
    def unique_refs(self):
        if len({q.ref for q in self.questions}) != len(self.questions):
            raise ValueError("ref 不能重复")
        return self


class DifficultyResult(BaseModel):
    ref: str
    difficulty: Difficulty
    confidence: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class DifficultyResponse(BaseModel):
    requestId: str
    modelVersion: Annotated[str, Field(pattern=r"^[a-zA-Z0-9._:/-]{1,128}$")]
    results: list[DifficultyResult]
