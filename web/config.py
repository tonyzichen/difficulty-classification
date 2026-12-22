"""服务配置；相对模型路径以启动时的工作目录为基准。"""

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    token: str = field(repr=False)
    checkpoint: Path = Path(__file__).resolve().parents[1] / "results/E3/best"
    device: str = "auto"
    host: str = "127.0.0.1"
    port: int = 8000
    max_questions: int = 32
    max_body_bytes: int = 1024 * 1024

    def __post_init__(self):
        if not self.token or self.token != self.token.strip() or not self.token.isascii():
            raise ValueError("DIFFICULTY_TOKEN 必须为非空 ASCII 凭据，且首尾不能有空白")
        if any(char.isspace() or not char.isprintable() for char in self.token):
            raise ValueError("DIFFICULTY_TOKEN 不能包含空白或控制字符")
        if self.device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("DIFFICULTY_DEVICE 必须为 auto/cpu/cuda/mps")
        if not 1 <= self.port <= 65535 or self.max_questions < 1 or self.max_body_bytes < 1:
            raise ValueError("端口、题数和请求体限制必须为有效正整数")

    @classmethod
    def from_env(cls, *, token=None, port=None):
        return cls(
            token=token if token is not None else os.environ.get("DIFFICULTY_TOKEN", ""),
            checkpoint=Path(os.environ.get("DIFFICULTY_CHECKPOINT", str(cls.checkpoint))),
            device=os.environ.get("DIFFICULTY_DEVICE", "auto"),
            host=os.environ.get("DIFFICULTY_HOST", "127.0.0.1"),
            port=port if port is not None else int(os.environ.get("DIFFICULTY_PORT", "8000")),
            max_questions=int(os.environ.get("DIFFICULTY_MAX_QUESTIONS", "32")),
            max_body_bytes=int(os.environ.get("DIFFICULTY_MAX_BODY_BYTES", str(1024 * 1024))),
        )
