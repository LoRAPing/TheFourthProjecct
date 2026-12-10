import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .source_statuses import SourceCheck

type JsonValue = (
    str | int | float | bool | list[JsonValue] | dict[str, JsonValue] | None
)
type JsonObject = dict[str, JsonValue]

REQUIRED_TEXT_FIELDS = ("context", "question")
ANSWER_FIELDS = ("answer", "reference_answer")
ANSWER_FIELD_LABEL = "|".join(ANSWER_FIELDS)
REQUIRED_FIELDS = (*REQUIRED_TEXT_FIELDS, ANSWER_FIELD_LABEL)
RECORD_ID_FIELD = "id"
DOCUMENT_ID_FIELD = "doc_id"
CHUNK_ID_FIELD = "chunk_id"
SOURCE_FIELD = "source"
COMPANY_FIELD = "company"
DOCUMENT_TYPE_FIELD = "doc_type"
TITLE_FIELD = "title"
PAGES_FIELD = "pages"
CLARIFICATION_FIELD = "clarification"
FIRST_PAGE_NUMBER = 1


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
    source: str | None = None
    company: str | None = None
    doc_type: str | None = None
    title: str | None = None
    pages: tuple[int, ...] | None = None
    clarification: JsonValue = None
    chunk_id: str | None = None
    source_check: SourceCheck | None = None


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


def is_non_empty_text(value: JsonValue) -> bool:
    return isinstance(value, str) and bool(value.strip())


def select_answer_text(record: Mapping[str, JsonValue]) -> str | None:
    for field_name in ANSWER_FIELDS:
        answer_value = record.get(field_name)
        if isinstance(answer_value, str) and answer_value.strip():
            return answer_value
    return None


def find_missing_required_fields(record: Mapping[str, JsonValue]) -> list[str]:
    missing_fields = [
        field_name
        for field_name in REQUIRED_TEXT_FIELDS
        if not is_non_empty_text(record.get(field_name))
    ]
    if select_answer_text(record) is None:
        missing_fields.append(ANSWER_FIELD_LABEL)
    return missing_fields


def build_qa_record(record: Mapping[str, JsonValue]) -> QaRecord:
    missing_fields = find_missing_required_fields(record)
    answer_text = select_answer_text(record)
    if missing_fields or answer_text is None:
        raise ValueError(f"필수 필드가 비어 있다: {missing_fields}")
    return QaRecord(
        context=str(record["context"]),
        question=str(record["question"]),
        reference_answer=answer_text,
        record_id=_read_optional_identifier(record, RECORD_ID_FIELD),
        doc_id=_read_optional_identifier(record, DOCUMENT_ID_FIELD),
        source=_read_optional_text(record, SOURCE_FIELD),
        company=_read_optional_text(record, COMPANY_FIELD),
        doc_type=_read_optional_text(record, DOCUMENT_TYPE_FIELD),
        title=_read_optional_text(record, TITLE_FIELD),
        pages=read_page_numbers(record),
        clarification=record.get(CLARIFICATION_FIELD),
        chunk_id=_read_optional_text(record, CHUNK_ID_FIELD),
    )


def read_page_numbers(record: Mapping[str, JsonValue]) -> tuple[int, ...] | None:
    pages_value = record.get(PAGES_FIELD)
    if not isinstance(pages_value, list) or not pages_value:
        return None
    page_numbers = [
        page_value
        for page_value in pages_value
        if isinstance(page_value, int)
        and not isinstance(page_value, bool)
        and page_value >= FIRST_PAGE_NUMBER
    ]
    if len(page_numbers) != len(pages_value):
        return None
    return tuple(page_numbers)


def _read_optional_text(record: Mapping[str, JsonValue], field_name: str) -> str | None:
    text_value = record.get(field_name)
    return text_value if isinstance(text_value, str) else None


def _read_optional_identifier(
    record: Mapping[str, JsonValue], field_name: str
) -> str | None:
    identifier_value = record.get(field_name)
    if isinstance(identifier_value, str | int) and not isinstance(
        identifier_value, bool
    ):
        return str(identifier_value)
    return None
