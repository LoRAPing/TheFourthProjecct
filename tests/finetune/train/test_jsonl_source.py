import hashlib
from pathlib import Path

import pytest

from kant4.finetune.train.jsonl_source import (
    JsonValue,
    QaRecord,
    build_qa_record,
    compute_file_sha256,
    find_missing_required_fields,
    read_jsonl_rows,
)

VALID_LINE = '{"id": 7, "context": "지문", "question": "질문", "answer": "답변"}'


def test_compute_file_sha256_hashes_file_bytes(tmp_path: Path) -> None:
    source_path = tmp_path / "rows.jsonl"
    source_path.write_bytes("한글\n".encode())

    assert (
        compute_file_sha256(source_path)
        == hashlib.sha256("한글\n".encode()).hexdigest()
    )


def test_read_jsonl_rows_keeps_original_line_numbers_across_blank_lines(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "rows.jsonl"
    source_lines = [VALID_LINE, "", "   ", "{broken", "[1, 2]", "", VALID_LINE]
    source_path.write_text("\n".join(source_lines) + "\n", encoding="utf-8")

    rows = read_jsonl_rows(source_path, {"answer": "reference_answer"})

    assert [row.row_number for row in rows] == [1, 4, 5, 7]
    first_record = rows[0].record
    second_error = rows[1].error
    assert rows[0].error is None
    assert first_record is not None
    assert first_record["reference_answer"] == "답변"
    assert rows[1].record is None
    assert second_error is not None
    assert second_error.startswith("parse_error")
    assert rows[2].error == "parse_error: not an object"


def test_read_jsonl_rows_accepts_byte_order_mark_and_crlf(tmp_path: Path) -> None:
    source_path = tmp_path / "rows.jsonl"
    source_path.write_bytes(("﻿" + VALID_LINE + "\r\n\r\n" + VALID_LINE).encode())

    rows = read_jsonl_rows(source_path, {})

    assert [(row.row_number, row.error) for row in rows] == [(1, None), (3, None)]


def test_find_missing_required_fields_lists_empty_or_non_text_fields() -> None:
    record: dict[str, JsonValue] = {
        "context": "지문",
        "question": "  ",
        "reference_answer": 3,
    }

    assert find_missing_required_fields(record) == ["question", "reference_answer"]
    assert find_missing_required_fields({}) == [
        "context",
        "question",
        "reference_answer",
    ]


def test_build_qa_record_reads_fields_and_optional_ids() -> None:
    record: dict[str, JsonValue] = {
        "id": 7,
        "doc_id": True,
        "context": "지문",
        "question": "질문",
        "reference_answer": "답",
    }

    assert build_qa_record(record) == QaRecord(
        "지문", "질문", "답", record_id="7", doc_id=None
    )
    with pytest.raises(ValueError, match="reference_answer"):
        build_qa_record({"context": "지문", "question": "질문"})
