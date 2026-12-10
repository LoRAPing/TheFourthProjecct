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


def test_load_dev_dataset_rejects_rows_that_training_prompt_cannot_use(
    tmp_path: Path,
) -> None:
    pdf_source_row = build_dev_row("q2")
    pdf_source_row["source"] = "가나전자_사업보고서.pdf"
    other_clarification_row = build_dev_row("q3")
    other_clarification_row["clarification"] = {
        "assistant": "어느 회사를 말하는지 알려 주세요.",
        "user_reply": "가나전자",
    }
    dev_path = write_jsonl(
        tmp_path / "dev.jsonl",
        [build_dev_row("q1"), pdf_source_row, other_clarification_row],
    )
    with pytest.raises(DevInputError) as raised:
        load_dev_dataset(dev_path, {})
    message = str(raised.value)
    assert "검사 실패 2건" in message
    assert "2행: 학습과 같은 프롬프트를 조립할 수 없다 (unconfirmed_source" in message
    assert (
        "3행: 학습과 같은 프롬프트를 조립할 수 없다 (invalid_clarification" in message
    )
    assert "1행" not in message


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
