"""실행에 사용할 프로필 하나를 선택하고, OOM 예외를 판별하고, 실행 ID 제작"""

from datetime import UTC, datetime
from typing import Literal

OUT_OF_MEMORY_ERROR_TYPE_NAME = "OutOfMemoryError"
OUT_OF_MEMORY_MESSAGE = "out of memory"

AttemptOutcome = Literal["passed", "oom", "failed"]


def is_out_of_memory_error(error: BaseException) -> bool:
    return (
        type(error).__name__ == OUT_OF_MEMORY_ERROR_TYPE_NAME
        or OUT_OF_MEMORY_MESSAGE in str(error).lower()
    )


def build_run_id(prefix: str, dataset_type: str, label: str, now: datetime) -> str:
    return f"{prefix}-{dataset_type}-{label}-{now.astimezone(UTC):%Y%m%dT%H%M%SZ}"
