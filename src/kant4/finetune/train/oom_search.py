"""실패한 프로필 기록, 다음 프로필 선택, 런타임 재시작 후 탐색 이어가기"""
# 자동 OOM 하향을 유지하면 필요

from datetime import UTC, datetime
from typing import Literal

from .settings import (
    CUSTOM_PROFILE_LABEL,
    ProfileChoice,
    SftRunSettings,
    build_indexed_profile_choice,
)

OUT_OF_MEMORY_ERROR_TYPE_NAME = "OutOfMemoryError"
OUT_OF_MEMORY_MESSAGE = "out of memory"
DEFAULT_PROFILE_INDEX = 0
DEFAULT_PROFILE_REASON = "기본 프로필"

AttemptOutcome = Literal["passed", "oom", "failed"]


def choose_configured_profile(settings: SftRunSettings) -> ProfileChoice | None:
    if settings.custom_profile is not None:
        if not settings.profile_choice_reason:
            raise ValueError(
                "custom_profile 을 쓰려면 profile_choice_reason 에 선택 이유를 적는다"
            )
        return ProfileChoice(
            profile_index=None,
            profile=settings.custom_profile,
            label=CUSTOM_PROFILE_LABEL,
            reason=settings.profile_choice_reason,
        )
    if settings.profile_index is not None:
        return build_indexed_profile_choice(
            settings.profile_index, settings.profile_choice_reason
        )
    return None


def choose_attempt_profile(settings: SftRunSettings) -> ProfileChoice:
    configured_choice = choose_configured_profile(settings)
    if configured_choice is not None:
        return configured_choice
    return build_indexed_profile_choice(DEFAULT_PROFILE_INDEX, DEFAULT_PROFILE_REASON)


def is_out_of_memory_error(error: BaseException) -> bool:
    return (
        type(error).__name__ == OUT_OF_MEMORY_ERROR_TYPE_NAME
        or OUT_OF_MEMORY_MESSAGE in str(error).lower()
    )


def build_run_id(prefix: str, dataset_type: str, label: str, now: datetime) -> str:
    return f"{prefix}-{dataset_type}-{label}-{now.astimezone(UTC):%Y%m%dT%H%M%SZ}"
