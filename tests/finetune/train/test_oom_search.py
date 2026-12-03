from datetime import datetime, timedelta, timezone

import pytest

from kant4.finetune.train.oom_search import build_run_id, is_out_of_memory_error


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

    assert build_run_id("qlora-sft", "raw_test", "b8x2-r64", korea_time) == (
        "qlora-sft-raw_test-b8x2-r64-20261202T031500Z"
    )
