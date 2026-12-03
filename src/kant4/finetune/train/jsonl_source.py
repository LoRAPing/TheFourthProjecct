"""	JSONL을 읽고 원본 줄 번호를 붙임. 필드 이름을 변환하고 필수 필드를 검증하며,
입력 파일의 SHA-256을 계산"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

type JsonValue = (
    str | int | float | bool | list[JsonValue] | dict[str, JsonValue] | None
)
type JsonObject = dict[str, JsonValue]

REQUIRED_FIELDS = ("context", "question", "reference_answer")
RECORD_ID_FIELD = "id"
DOCUMENT_ID_FIELD = "doc_id"


@dataclass(frozen=True)
class SourceRow:
    row_number: int
    record: JsonObject | None
    error: str | None


@dataclass(frozen=True)
class QaRecord:
    context: str
    question: str
    reference_answer: str
    record_id: str | None
    doc_id: str | None


def compute_file_sha256(path: str | Path) -> str:
    with open(path, "rb") as source_file:
        return hashlib.file_digest(source_file, "sha256").hexdigest()


def read_jsonl_rows(
    path: str | Path, field_mapping: Mapping[str, str]
) -> list[SourceRow]:
    rows: list[SourceRow] = []
    with open(path, "rb") as source_file:
        for row_number, raw_line in enumerate(source_file, start=1):
            if raw_line.strip():
                rows.append(_parse_jsonl_line(row_number, raw_line, field_mapping))
    return rows


def _parse_jsonl_line(
    row_number: int, raw_line: bytes, field_mapping: Mapping[str, str]
) -> SourceRow:
    try:
        parsed_value: JsonValue = json.loads(raw_line.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        return SourceRow(
            row_number=row_number, record=None, error=f"parse_error: {error}"
        )
    if not isinstance(parsed_value, dict):
        return SourceRow(
            row_number=row_number, record=None, error="parse_error: not an object"
        )
    renamed_record = {
        field_mapping.get(field_name, field_name): field_value
        for field_name, field_value in parsed_value.items()
    }
    return SourceRow(row_number=row_number, record=renamed_record, error=None)


def find_missing_required_fields(record: Mapping[str, JsonValue]) -> list[str]:
    return [
        field_name
        for field_name in REQUIRED_FIELDS
        if not _is_non_empty_text(record.get(field_name))
    ]


def build_qa_record(record: Mapping[str, JsonValue]) -> QaRecord:
    missing_fields = find_missing_required_fields(record)
    if missing_fields:
        raise ValueError(f"필수 필드가 비어 있다: {missing_fields}")
    return QaRecord(
        context=str(record["context"]),
        question=str(record["question"]),
        reference_answer=str(record["reference_answer"]),
        record_id=_read_optional_identifier(record, RECORD_ID_FIELD),
        doc_id=_read_optional_identifier(record, DOCUMENT_ID_FIELD),
    )


def _is_non_empty_text(value: JsonValue) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _read_optional_identifier(
    record: Mapping[str, JsonValue], field_name: str
) -> str | None:
    identifier_value = record.get(field_name)
    if isinstance(identifier_value, str | int) and not isinstance(
        identifier_value, bool
    ):
        return str(identifier_value)
    return None
