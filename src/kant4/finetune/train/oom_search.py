import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, TypedDict, cast

from .jsonl_source import JsonValue
from .manifests import write_json_atomically
from .settings import (
    CUSTOM_PROFILE_LABEL,
    OOM_FALLBACK_PROFILES,
    ProfileChoice,
    ProfileRecord,
    SftRunSettings,
    TrainProfile,
    build_indexed_profile_choice,
)

OUT_OF_MEMORY_ERROR_TYPE_NAME = "OutOfMemoryError"
OUT_OF_MEMORY_MESSAGE = "out of memory"

AttemptOutcome = Literal["passed", "oom", "failed"]


class SearchKey(TypedDict):
    model_id: str
    model_revision: str | None
    max_total_tokens: int
    file_sha256: str
    over_limit_included: bool


class AttemptRecord(TypedDict):
    run_id: str
    search_key: SearchKey
    profile_index: int | None
    profile: ProfileRecord
    label: str
    reason: str | None
    outcome: AttemptOutcome
    failure_stage: str | None
    peak_vram_gib: float | None
    peak_vram_basis: str | None
    first_step_passed: bool
    recorded_at: str


def build_search_key(
    settings: SftRunSettings, file_sha256: str, over_limit_included: bool
) -> SearchKey:
    return SearchKey(
        model_id=settings.model_id,
        model_revision=settings.model_revision,
        max_total_tokens=settings.max_total_tokens,
        file_sha256=file_sha256,
        over_limit_included=over_limit_included,
    )


def read_attempt_records(log_path: str | Path) -> list[AttemptRecord]:
    if not Path(log_path).exists():
        return []
    loaded_value: JsonValue = json.loads(Path(log_path).read_text(encoding="utf-8"))
    if not isinstance(loaded_value, list) or not all(
        isinstance(record, dict) for record in loaded_value
    ):
        raise TypeError(f"{log_path} 는 시도 기록 객체의 JSON 배열이어야 한다")
    return cast(list[AttemptRecord], loaded_value)


def append_attempt_record(log_path: str | Path, record: AttemptRecord) -> None:
    write_json_atomically(log_path, [*read_attempt_records(log_path), record])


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


def _rebuild_profile_choice(record: AttemptRecord) -> ProfileChoice:
    return ProfileChoice(
        profile_index=record["profile_index"],
        profile=TrainProfile(**record["profile"]),
        label=record["label"],
        reason=record["reason"],
    )


def _keep_latest_attempt_per_profile(
    attempts: Sequence[AttemptRecord],
) -> list[AttemptRecord]:
    latest_by_profile: dict[int | None, AttemptRecord] = {}
    for attempt in attempts:
        latest_by_profile.pop(attempt["profile_index"], None)
        latest_by_profile[attempt["profile_index"]] = attempt
    return list(latest_by_profile.values())


def choose_next_search_profile(
    attempts: Sequence[AttemptRecord], search_key: SearchKey
) -> ProfileChoice | None:
    latest_attempts = _keep_latest_attempt_per_profile(
        [attempt for attempt in attempts if attempt["search_key"] == search_key]
    )
    passed_attempts = [
        attempt for attempt in latest_attempts if attempt["outcome"] == "passed"
    ]
    if passed_attempts:
        return _rebuild_profile_choice(passed_attempts[-1])
    oom_indexes = {
        attempt["profile_index"]
        for attempt in latest_attempts
        if attempt["outcome"] == "oom" and attempt["profile_index"] is not None
    }
    remaining_profile_indexes = [
        profile_index
        for profile_index in range(len(OOM_FALLBACK_PROFILES))
        if profile_index not in oom_indexes
    ]
    if not remaining_profile_indexes:
        return None
    if not oom_indexes:
        return build_indexed_profile_choice(0, "최초 시도")
    highest_oom_index = max(oom_indexes)
    smaller_profile_indexes = [
        profile_index
        for profile_index in remaining_profile_indexes
        if profile_index > highest_oom_index
    ]
    if smaller_profile_indexes:
        return build_indexed_profile_choice(
            smaller_profile_indexes[0], f"{highest_oom_index}번 프로필 OOM 이후 하향"
        )
    return build_indexed_profile_choice(
        remaining_profile_indexes[0],
        f"{highest_oom_index}번 프로필 OOM 이후 남은 프로필 탐색",
    )


def choose_next_profile(
    settings: SftRunSettings, attempts: Sequence[AttemptRecord], search_key: SearchKey
) -> ProfileChoice | None:
    configured_choice = choose_configured_profile(settings)
    if configured_choice is not None:
        return configured_choice
    return choose_next_search_profile(attempts, search_key)


def is_out_of_memory_error(error: BaseException) -> bool:
    return (
        type(error).__name__ == OUT_OF_MEMORY_ERROR_TYPE_NAME
        or OUT_OF_MEMORY_MESSAGE in str(error).lower()
    )


def build_run_id(prefix: str, dataset_type: str, label: str, now: datetime) -> str:
    return f"{prefix}-{dataset_type}-{label}-{now.astimezone(UTC):%Y%m%dT%H%M%SZ}"
