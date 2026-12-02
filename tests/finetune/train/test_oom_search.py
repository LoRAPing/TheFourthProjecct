import dataclasses
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from kant4.finetune.train.oom_search import (
    AttemptOutcome,
    AttemptRecord,
    SearchKey,
    append_attempt_record,
    build_run_id,
    build_search_key,
    choose_next_profile,
    choose_next_search_profile,
    is_out_of_memory_error,
    read_attempt_records,
)
from kant4.finetune.train.settings import (
    OOM_FALLBACK_PROFILES,
    ProfileChoice,
    SftRunSettings,
    TrainProfile,
    build_profile_record,
)

FILE_SHA256 = "c" * 64


def build_attempt(
    search_key: SearchKey, profile_index: int, outcome: AttemptOutcome
) -> AttemptRecord:
    return AttemptRecord(
        run_id=f"run-{profile_index}",
        search_key=search_key,
        profile_index=profile_index,
        profile=build_profile_record(OOM_FALLBACK_PROFILES[profile_index]),
        label="initial" if profile_index == 0 else f"fallback-{profile_index}",
        reason=None,
        outcome=outcome,
        failure_stage="first_step" if outcome != "passed" else None,
        peak_vram_gib=None,
        peak_vram_basis=None,
        first_step_passed=outcome == "passed",
        recorded_at="2026-12-02T03:00:00+00:00",
    )


@pytest.fixture
def search_key(sft_settings: SftRunSettings) -> SearchKey:
    return build_search_key(sft_settings, FILE_SHA256, True)


def test_build_search_key_uses_model_token_limit_and_file_hash(
    search_key: SearchKey,
) -> None:
    assert search_key == {
        "model_id": "unsloth/Qwen3-14B",
        "model_revision": None,
        "max_total_tokens": 4096,
        "file_sha256": FILE_SHA256,
        "over_limit_included": True,
    }


def test_attempt_records_append_in_order_and_start_empty(
    tmp_path: Path, search_key: SearchKey
) -> None:
    log_path = tmp_path / "oom_attempts.json"
    assert read_attempt_records(log_path) == []

    append_attempt_record(log_path, build_attempt(search_key, 0, "oom"))
    append_attempt_record(log_path, build_attempt(search_key, 1, "passed"))

    assert [record["outcome"] for record in read_attempt_records(log_path)] == [
        "oom",
        "passed",
    ]
    assert isinstance(json.loads(log_path.read_text(encoding="utf-8")), list)


def test_read_attempt_records_rejects_non_array(tmp_path: Path) -> None:
    log_path = tmp_path / "oom_attempts.json"
    log_path.write_text('{"outcome": "oom"}', encoding="utf-8")

    with pytest.raises(TypeError, match="JSON 배열"):
        read_attempt_records(log_path)


def test_choose_next_profile_steps_down_after_each_oom(
    sft_settings: SftRunSettings, search_key: SearchKey
) -> None:
    attempts: list[AttemptRecord] = []
    chosen_indexes: list[int] = []
    while (
        choice := choose_next_profile(sft_settings, attempts, search_key)
    ) is not None:
        assert choice.profile_index is not None
        chosen_indexes.append(choice.profile_index)
        attempts.append(build_attempt(search_key, choice.profile_index, "oom"))

    assert chosen_indexes == [0, 1, 2, 3, 4, 5]


def test_choose_next_profile_ignores_other_keys_and_retries_failed(
    sft_settings: SftRunSettings, search_key: SearchKey
) -> None:
    other_key: SearchKey = {**search_key, "file_sha256": "d" * 64}
    excluded_key: SearchKey = {**search_key, "over_limit_included": False}
    attempts = [
        build_attempt(other_key, 0, "oom"),
        build_attempt(excluded_key, 0, "oom"),
        build_attempt(search_key, 0, "failed"),
    ]

    choice = choose_next_profile(sft_settings, attempts, search_key)

    assert choice is not None
    assert (choice.profile_index, choice.label) == (0, "initial")


def test_choose_next_profile_reuses_passed_profile(
    sft_settings: SftRunSettings, search_key: SearchKey
) -> None:
    attempts = [
        build_attempt(search_key, 0, "oom"),
        build_attempt(search_key, 1, "passed"),
    ]

    choice = choose_next_profile(sft_settings, attempts, search_key)

    assert choice is not None
    assert (choice.profile_index, choice.profile) == (1, OOM_FALLBACK_PROFILES[1])


def test_choose_next_profile_steps_down_when_passed_profile_later_hits_oom(
    sft_settings: SftRunSettings, search_key: SearchKey
) -> None:
    attempts = [
        build_attempt(search_key, 0, "oom"),
        build_attempt(search_key, 1, "passed"),
        build_attempt(search_key, 1, "oom"),
    ]

    choice = choose_next_profile(sft_settings, attempts, search_key)

    assert choice is not None
    assert (choice.profile_index, choice.reason) == (2, "1번 프로필 OOM 이후 하향")


def test_choose_next_profile_reuses_latest_passed_after_older_oom(
    sft_settings: SftRunSettings, search_key: SearchKey
) -> None:
    attempts = [
        build_attempt(search_key, 0, "passed"),
        build_attempt(search_key, 0, "oom"),
        build_attempt(search_key, 1, "passed"),
        build_attempt(search_key, 0, "passed"),
    ]

    choice = choose_next_profile(sft_settings, attempts, search_key)

    assert choice is not None
    assert choice.profile_index == 0


def test_choose_next_profile_ends_search_instead_of_repeating_oom_profile(
    sft_settings: SftRunSettings, search_key: SearchKey
) -> None:
    attempts = [build_attempt(search_key, 0, "passed")]
    chosen_indexes: list[int] = []
    while (
        choice := choose_next_profile(sft_settings, attempts, search_key)
    ) is not None and len(chosen_indexes) <= len(OOM_FALLBACK_PROFILES):
        assert choice.profile_index is not None
        chosen_indexes.append(choice.profile_index)
        attempts.append(build_attempt(search_key, choice.profile_index, "oom"))

    assert chosen_indexes == [0, 1, 2, 3, 4, 5]


def test_choose_next_profile_prefers_settings_and_requires_custom_reason(
    sft_settings: SftRunSettings, search_key: SearchKey
) -> None:
    custom_settings = dataclasses.replace(
        sft_settings, custom_profile=TrainProfile(1, 16, 32, 32)
    )
    indexed_settings = dataclasses.replace(sft_settings, profile_index=3)
    oom_attempts = [build_attempt(search_key, 0, "oom")]

    with pytest.raises(ValueError, match="profile_choice_reason"):
        choose_next_profile(custom_settings, oom_attempts, search_key)
    custom_choice = choose_next_profile(
        dataclasses.replace(
            custom_settings, profile_choice_reason="optimizer 상태 병목"
        ),
        oom_attempts,
        search_key,
    )
    indexed_choice = choose_next_profile(indexed_settings, oom_attempts, search_key)

    assert isinstance(custom_choice, ProfileChoice)
    assert isinstance(indexed_choice, ProfileChoice)
    assert (custom_choice.label, custom_choice.reason) == (
        "custom",
        "optimizer 상태 병목",
    )
    assert (indexed_choice.profile_index, indexed_choice.label) == (3, "fallback-3")


def test_choose_next_search_profile_returns_none_after_last_profile_oom(
    search_key: SearchKey,
) -> None:
    exhausted_attempts = [
        build_attempt(search_key, profile_index, "oom")
        for profile_index in range(len(OOM_FALLBACK_PROFILES))
    ]

    assert choose_next_search_profile(exhausted_attempts, search_key) is None
    assert choose_next_search_profile(exhausted_attempts[:-1], search_key) == (
        choose_next_profile(
            SftRunSettings(dataset_path="x.jsonl", dataset_type="raw_test"),
            exhausted_attempts[:-1],
            search_key,
        )
    )


def test_choose_next_search_profile_tries_remaining_profiles_after_fixed_last_oom(
    search_key: SearchKey,
) -> None:
    last_index = len(OOM_FALLBACK_PROFILES) - 1
    attempts = [build_attempt(search_key, last_index, "oom")]
    chosen_indexes: list[int] = []
    while (choice := choose_next_search_profile(attempts, search_key)) is not None:
        assert choice.profile_index is not None
        chosen_indexes.append(choice.profile_index)
        attempts.append(build_attempt(search_key, choice.profile_index, "oom"))

    assert chosen_indexes == list(range(last_index))


class OutOfMemoryError(RuntimeError):
    pass


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (OutOfMemoryError("allocation failed"), True),
        (RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"), True),
        (ValueError("loss is nan"), False),
    ],
)
def test_is_out_of_memory_error_detects_by_type_name_or_message(
    error: BaseException, expected: bool
) -> None:
    assert is_out_of_memory_error(error) is expected


def test_build_run_id_uses_utc_compact_timestamp() -> None:
    korea_time = datetime(2026, 12, 2, 12, 15, tzinfo=timezone(timedelta(hours=9)))

    assert build_run_id("qlora-sft", "raw_test", "initial", korea_time) == (
        "qlora-sft-raw_test-initial-20261202T031500Z"
    )
