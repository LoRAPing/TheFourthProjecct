from datetime import UTC, datetime
from pathlib import Path

import pytest

from kant4.finetune.train.oom_search import (
    build_run_dir,
    build_run_id,
    is_out_of_memory_error,
)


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


@pytest.mark.parametrize(
    ("now", "expected_date", "expected_name"),
    [
        (datetime(2026, 12, 3, 6, 15, tzinfo=UTC), "20261203", "151500"),
        (datetime(2026, 12, 2, 14, 59, 59, tzinfo=UTC), "20261202", "235959"),
        (datetime(2026, 12, 2, 15, 0, tzinfo=UTC), "20261203", "000000"),
    ],
)
def test_build_run_dir_groups_by_name_and_korea_date(
    tmp_path: Path, now: datetime, expected_date: str, expected_name: str
) -> None:
    run_dir = build_run_dir(tmp_path, "LJS", "raw_test", "b8x2-r64", now)

    assert run_dir == (
        tmp_path / "LJS" / expected_date / f"{expected_name}-raw_test-b8x2-r64"
    )


def test_build_run_id_joins_parts_below_output_root(tmp_path: Path) -> None:
    run_dir = tmp_path / "LJS" / "20261203" / "151500-raw_test-b8x2-r64"

    assert build_run_id(tmp_path, run_dir) == "LJS-20261203-151500-raw_test-b8x2-r64"


def test_build_run_id_returns_folder_name_for_old_or_outside_run_dir(
    tmp_path: Path,
) -> None:
    old_run_dir = tmp_path / "qlora-sft-raw_test-b8x2-r64-20261203T061500Z"
    outside_run_dir = tmp_path.parent / "elsewhere" / "run-1"

    assert build_run_id(tmp_path, old_run_dir) == old_run_dir.name
    assert build_run_id(tmp_path / "runs", outside_run_dir) == "run-1"
