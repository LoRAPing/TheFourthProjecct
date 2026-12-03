"""실행에 사용할 프로필 하나를 선택하고, OOM 예외를 판별하고, 실행 ID 제작"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

OUT_OF_MEMORY_ERROR_TYPE_NAME = "OutOfMemoryError"
OUT_OF_MEMORY_MESSAGE = "out of memory"
KOREA_TIMEZONE = timezone(timedelta(hours=9))

AttemptOutcome = Literal["passed", "oom", "failed"]


def is_out_of_memory_error(error: BaseException) -> bool:
    return (
        type(error).__name__ == OUT_OF_MEMORY_ERROR_TYPE_NAME
        or OUT_OF_MEMORY_MESSAGE in str(error).lower()
    )


def build_run_dir(
    output_root: str | Path, prefix: str, dataset_type: str, label: str, now: datetime
) -> Path:
    korea_now = now.astimezone(KOREA_TIMEZONE)
    return (
        Path(output_root)
        / prefix
        / f"{korea_now:%Y%m%d}"
        / f"{korea_now:%H%M%S}-{dataset_type}-{label}"
    )


def build_run_id(output_root: str | Path, run_dir: str | Path) -> str:
    run_path = Path(run_dir)
    if not run_path.is_relative_to(output_root):
        return run_path.name
    relative_parts = run_path.relative_to(output_root).parts
    return "-".join(relative_parts) if len(relative_parts) > 1 else run_path.name
