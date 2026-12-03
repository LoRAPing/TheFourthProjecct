import dataclasses
from datetime import datetime, timedelta, timezone

import pytest

from kant4.finetune.train.oom_search import (
    build_run_id,
    choose_attempt_profile,
    choose_configured_profile,
    is_out_of_memory_error,
)
from kant4.finetune.train.settings import (
    OOM_FALLBACK_PROFILES,
    SftRunSettings,
    TrainProfile,
)


def test_choose_configured_profile_prefers_custom_and_requires_reason(
    sft_settings: SftRunSettings,
) -> None:
    custom_settings = dataclasses.replace(
        sft_settings, custom_profile=TrainProfile(1, 16, 32, 32), profile_index=3
    )

    with pytest.raises(ValueError, match="profile_choice_reason"):
        choose_configured_profile(custom_settings)
    custom_choice = choose_configured_profile(
        dataclasses.replace(
            custom_settings, profile_choice_reason="optimizer 상태 병목"
        )
    )
    indexed_choice = choose_configured_profile(
        dataclasses.replace(sft_settings, profile_index=3)
    )

    assert custom_choice is not None
    assert indexed_choice is not None
    assert (custom_choice.label, custom_choice.reason) == (
        "custom",
        "optimizer 상태 병목",
    )
    assert custom_choice.profile == TrainProfile(1, 16, 32, 32)
    assert (indexed_choice.profile_index, indexed_choice.label) == (3, "fallback-3")
    assert choose_configured_profile(sft_settings) is None


def test_choose_attempt_profile_uses_settings_or_default_first_profile(
    sft_settings: SftRunSettings,
) -> None:
    default_choice = choose_attempt_profile(sft_settings)
    indexed_choice = choose_attempt_profile(
        dataclasses.replace(sft_settings, profile_index=2)
    )

    assert (default_choice.profile_index, default_choice.label) == (0, "initial")
    assert default_choice.profile == OOM_FALLBACK_PROFILES[0]
    assert default_choice.reason == "기본 프로필"
    assert indexed_choice.profile == OOM_FALLBACK_PROFILES[2]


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
