from pathlib import Path

import pytest

from kant4.finetune.evaluate.dev_input import (
    DevInputError,
    load_dev_dataset,
    select_eval_records,
)
from kant4.finetune.train.jsonl_source import compute_file_sha256
from tests.finetune.evaluate.run_dir_builders import build_dev_row, write_jsonl


def test_load_dev_dataset_reads_records_and_sha256(tmp_path: Path) -> None:
    dev_path = write_jsonl(
        tmp_path / "dev.jsonl", [build_dev_row("q1"), build_dev_row("q2")]
    )
    dataset = load_dev_dataset(dev_path, {})
    assert [record.record_id for record in dataset.records] == ["q1", "q2"]
    assert dataset.records[0].reference_answer == "1조 2,345억원"
    assert dataset.file_sha256 == compute_file_sha256(dev_path)


def test_load_dev_dataset_applies_field_mapping(tmp_path: Path) -> None:
    row = build_dev_row("q1")
    row["query"] = row.pop("question")
    dev_path = write_jsonl(tmp_path / "dev.jsonl", [row])
    dataset = load_dev_dataset(dev_path, {"query": "question"})
    assert dataset.records[0].question == "매출액은?"


def test_load_dev_dataset_rejects_missing_required_field(tmp_path: Path) -> None:
    row = build_dev_row("q1")
    del row["context"]
    dev_path = write_jsonl(tmp_path / "dev.jsonl", [row])
    with pytest.raises(DevInputError, match="1행: 필수 필드 없음"):
        load_dev_dataset(dev_path, {})


def test_load_dev_dataset_rejects_duplicate_record_ids(tmp_path: Path) -> None:
    dev_path = write_jsonl(
        tmp_path / "dev.jsonl", [build_dev_row("q1"), build_dev_row("q1")]
    )
    with pytest.raises(DevInputError, match="record_id 중복"):
        load_dev_dataset(dev_path, {})


def test_load_dev_dataset_rejects_row_without_record_id(tmp_path: Path) -> None:
    row = build_dev_row("q1")
    del row["id"]
    dev_path = write_jsonl(tmp_path / "dev.jsonl", [row])
    with pytest.raises(DevInputError, match="record_id"):
        load_dev_dataset(dev_path, {})


def test_load_dev_dataset_rejects_broken_json_line(tmp_path: Path) -> None:
    dev_path = tmp_path / "dev.jsonl"
    dev_path.write_text('{"id": "q1"\n', encoding="utf-8")
    with pytest.raises(DevInputError, match="parse_error"):
        load_dev_dataset(dev_path, {})


def test_load_dev_dataset_rejects_empty_file(tmp_path: Path) -> None:
    dev_path = tmp_path / "dev.jsonl"
    dev_path.write_text("\n", encoding="utf-8")
    with pytest.raises(DevInputError, match="읽은 행이 없다"):
        load_dev_dataset(dev_path, {})


@pytest.mark.parametrize(("max_eval_rows", "expected_count"), [(None, 3), (2, 2)])
def test_select_eval_records_limits_rows(
    tmp_path: Path, max_eval_rows: int | None, expected_count: int
) -> None:
    dev_path = write_jsonl(
        tmp_path / "dev.jsonl", [build_dev_row(f"q{index}") for index in range(3)]
    )
    dataset = load_dev_dataset(dev_path, {})
    assert len(select_eval_records(dataset, max_eval_rows)) == expected_count
