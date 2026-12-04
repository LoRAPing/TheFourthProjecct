import hashlib
from pathlib import Path

import pytest

from kant4.finetune.train.jsonl_source import (
    JsonValue,
    QaRecord,
    build_qa_record,
    compute_file_sha256,
    find_missing_required_fields,
    is_non_empty_text,
    read_jsonl_rows,
    read_page_numbers,
    select_answer_text,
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

    assert find_missing_required_fields(record) == [
        "question",
        "answer|reference_answer",
    ]
    assert find_missing_required_fields({}) == [
        "context",
        "question",
        "answer|reference_answer",
    ]
    assert (
        find_missing_required_fields(
            {"context": "지문", "question": "질문", "answer": "평문 답"}
        )
        == []
    )


@pytest.mark.parametrize(
    ("record", "expected_answer"),
    [
        ({"answer": "평문", "reference_answer": "{}"}, "평문"),
        ({"answer": "  ", "reference_answer": "세 키 JSON"}, "세 키 JSON"),
        ({"answer": None, "reference_answer": "세 키 JSON"}, "세 키 JSON"),
        ({"reference_answer": "세 키 JSON"}, "세 키 JSON"),
        ({"answer": 3}, None),
        ({}, None),
    ],
)
def test_select_answer_text_prefers_answer_then_reference_answer(
    record: dict[str, JsonValue], expected_answer: str | None
) -> None:
    assert select_answer_text(record) == expected_answer


def test_is_non_empty_text_requires_visible_string() -> None:
    assert [is_non_empty_text(value) for value in ("가", " ", "", 3, None)] == [
        True,
        False,
        False,
        False,
        False,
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


def test_build_qa_record_reads_plain_answer_header_fields_and_clarification() -> None:
    clarification: dict[str, JsonValue] = {"assistant": "되묻기", "user_reply": "LG"}
    record: dict[str, JsonValue] = {
        "id": 515,
        "doc_id": 12001,
        "company": "LG전자",
        "doc_type": "금전대여결정",
        "source": "LG전자_금전대여결정.md",
        "title": "1. 대여 상대",
        "pages": [2, 3],
        "chunk_id": "LG전자_금전대여결정#4",
        "context": "지문",
        "question": "질문",
        "answer": "평문 답",
        "reference_answer": "쓰지 않는 값",
        "answer_model": "모델",
        "clarification": clarification,
    }

    assert build_qa_record(record) == QaRecord(
        context="지문",
        question="질문",
        reference_answer="평문 답",
        record_id="515",
        doc_id="12001",
        source="LG전자_금전대여결정.md",
        company="LG전자",
        doc_type="금전대여결정",
        title="1. 대여 상대",
        pages=(2, 3),
        clarification=clarification,
        chunk_id="LG전자_금전대여결정#4",
    )


def test_build_qa_record_treats_non_text_header_fields_as_missing() -> None:
    qa_record = build_qa_record(
        {
            "context": "지문",
            "question": "질문",
            "answer": "답",
            "company": 3,
            "source": None,
            "title": ["제목"],
            "chunk_id": 4,
        }
    )

    assert (qa_record.company, qa_record.source, qa_record.title) == (
        None,
        None,
        None,
    )
    assert (qa_record.pages, qa_record.clarification) == (None, None)
    assert (qa_record.chunk_id, qa_record.source_check) == (None, None)


@pytest.mark.parametrize(
    ("pages", "expected_pages"),
    [
        ([3], (3,)),
        ([3, 4], (3, 4)),
        ([], None),
        ([0], None),
        ([True], None),
        ([3, "4"], None),
        ("3", None),
        (None, None),
    ],
)
def test_read_page_numbers_keeps_only_confirmed_positive_integer_lists(
    pages: JsonValue, expected_pages: tuple[int, ...] | None
) -> None:
    assert read_page_numbers({"pages": pages}) == expected_pages
