from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict

from kant4.rag.context.assembler import SOURCE_ID_PREFIX
from kant4.rag.indexing.chunker import build_chunks, trim_piece
from kant4.shared_model.types import Chunk, ContextItem, SourceDocument

from .jsonl_source import QaRecord
from .row_exclusions import ExcludedReason

TRAINING_CONTEXT_SOURCE_ID = f"{SOURCE_ID_PREFIX}1"
UNNAMED_TRAINING_CHUNK_ID = "training-context"
SOURCE_FILE_SUFFIX = ".md"
SOURCE_NAME_SEPARATOR = "_"
PATH_SEPARATOR_CHARACTERS = frozenset("/\\")
WINDOWS_FORBIDDEN_FILENAME_CHARACTERS = frozenset('<>:"|?*')
FIRST_PRINTABLE_CODE_POINT = 0x20
DELETE_CODE_POINT = 0x7F

SourceOrigin = Literal["row", "company_doc_type", "index_chunk"]
TitleOrigin = Literal["row", "heading", "index_chunk", "none"]
PageOrigin = Literal["row", "index_chunk", "none"]


@dataclass(frozen=True)
class ContextHeaderOrigin:
    source: SourceOrigin
    title: TitleOrigin
    pages: PageOrigin


class ContextHeaderOriginCounts(TypedDict):
    source_from_row: int
    source_from_company_doc_type: int
    source_from_index_chunk: int
    title_from_row: int
    title_from_heading: int
    title_from_index_chunk: int
    title_missing: int
    pages_from_row: int
    pages_from_index_chunk: int
    pages_missing: int


def is_control_character(character: str) -> bool:
    code_point = ord(character)
    return code_point < FIRST_PRINTABLE_CODE_POINT or code_point == DELETE_CODE_POINT


def find_file_name_problem(name: str) -> str | None:
    if not name:
        return "빈 값"
    if name != name.strip():
        return "앞뒤 공백"
    if any(character in PATH_SEPARATOR_CHARACTERS for character in name):
        return "경로 구분자(/ \\)"
    if any(character in WINDOWS_FORBIDDEN_FILENAME_CHARACTERS for character in name):
        return '파일 이름 금지 문자(< > : " | ? *)'
    if any(is_control_character(character) for character in name):
        return "제어 문자"
    return None


def _confirm_row_source(source: str) -> str | ExcludedReason:
    problem = find_file_name_problem(source)
    if problem is None and Path(source).suffix != SOURCE_FILE_SUFFIX:
        problem = f"색인 문서 확장자({SOURCE_FILE_SUFFIX}) 아님"
    if problem is not None:
        return ExcludedReason(
            code="unconfirmed_source",
            detail=f"source 에 {problem} 이 있어 색인 파일 이름으로 확정할 수 없다",
        )
    return source


def _build_company_doc_type_source(
    company: str | None, doc_type: str | None
) -> str | ExcludedReason:
    for field_name, field_value in (("company", company), ("doc_type", doc_type)):
        problem = (
            "빈 값" if field_value is None else find_file_name_problem(field_value)
        )
        if problem is not None:
            return ExcludedReason(
                code="unconfirmed_source",
                detail=(
                    f"source 가 없고 {field_name} 에 {problem} 이 있어 "
                    "색인 파일 이름을 확정할 수 없다"
                ),
            )
    return f"{company}{SOURCE_NAME_SEPARATOR}{doc_type}{SOURCE_FILE_SUFFIX}"


def resolve_chunk_source(record: QaRecord) -> str | ExcludedReason:
    if record.source is not None:
        return _confirm_row_source(record.source)
    return _build_company_doc_type_source(record.company, record.doc_type)


def has_row_title(record: QaRecord) -> bool:
    return record.title is not None and bool(record.title.strip())


def derive_heading_title(source: str, context: str) -> str | None:
    whole_context_document = SourceDocument(
        doc_id=Path(source).stem, source=source, text=context
    )
    return build_chunks(whole_context_document, [trim_piece(context)])[0].title


def resolve_chunk_title(record: QaRecord, source: str) -> str | None:
    if has_row_title(record):
        return record.title
    return derive_heading_title(source, record.context)


def find_index_header_chunk(record: QaRecord) -> Chunk | None:
    if record.source_check is None:
        return None
    return record.source_check.index_chunk


def build_index_header_chunk(record: QaRecord, index_chunk: Chunk) -> Chunk:
    return Chunk(
        chunk_id=index_chunk.chunk_id,
        doc_id=index_chunk.doc_id,
        source=index_chunk.source,
        title=index_chunk.title,
        pages=index_chunk.pages,
        text=record.context,
    )


def build_training_chunk(record: QaRecord) -> Chunk | ExcludedReason:
    index_chunk = find_index_header_chunk(record)
    if index_chunk is not None:
        return build_index_header_chunk(record, index_chunk)
    source = resolve_chunk_source(record)
    if isinstance(source, ExcludedReason):
        return source
    return Chunk(
        chunk_id=record.record_id or UNNAMED_TRAINING_CHUNK_ID,
        doc_id=Path(source).stem,
        source=source,
        title=resolve_chunk_title(record, source),
        pages=record.pages,
        text=record.context,
    )


def build_context_items(record: QaRecord) -> list[ContextItem] | ExcludedReason:
    training_chunk = build_training_chunk(record)
    if isinstance(training_chunk, ExcludedReason):
        return training_chunk
    return [ContextItem(source_id=TRAINING_CONTEXT_SOURCE_ID, chunk=training_chunk)]


def describe_index_header_origin(index_header_chunk: Chunk) -> ContextHeaderOrigin:
    return ContextHeaderOrigin(
        source="index_chunk",
        title="index_chunk" if index_header_chunk.title else "none",
        pages="index_chunk" if index_header_chunk.pages else "none",
    )


def describe_context_header_origin(record: QaRecord) -> ContextHeaderOrigin:
    training_chunk = build_training_chunk(record)
    if isinstance(training_chunk, ExcludedReason):
        raise ValueError(
            f"검색 자료 헤더를 만들 수 없는 행이다({training_chunk.detail}). "
            "데이터 준비를 통과한 행만 넘긴다."
        )
    if find_index_header_chunk(record) is not None:
        return describe_index_header_origin(training_chunk)
    title_origin: TitleOrigin = "none"
    if has_row_title(record):
        title_origin = "row"
    elif training_chunk.title is not None:
        title_origin = "heading"
    return ContextHeaderOrigin(
        source="row" if record.source is not None else "company_doc_type",
        title=title_origin,
        pages="row" if record.pages is not None else "none",
    )


def count_context_header_origins(
    records: Sequence[QaRecord],
) -> ContextHeaderOriginCounts:
    origins = [describe_context_header_origin(record) for record in records]
    return ContextHeaderOriginCounts(
        source_from_row=sum(origin.source == "row" for origin in origins),
        source_from_company_doc_type=sum(
            origin.source == "company_doc_type" for origin in origins
        ),
        source_from_index_chunk=sum(
            origin.source == "index_chunk" for origin in origins
        ),
        title_from_row=sum(origin.title == "row" for origin in origins),
        title_from_heading=sum(origin.title == "heading" for origin in origins),
        title_from_index_chunk=sum(origin.title == "index_chunk" for origin in origins),
        title_missing=sum(origin.title == "none" for origin in origins),
        pages_from_row=sum(origin.pages == "row" for origin in origins),
        pages_from_index_chunk=sum(origin.pages == "index_chunk" for origin in origins),
        pages_missing=sum(origin.pages == "none" for origin in origins),
    )
