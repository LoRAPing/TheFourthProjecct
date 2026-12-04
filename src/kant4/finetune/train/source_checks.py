import dataclasses
from collections.abc import Sequence

from kant4.shared_model.types import Chunk

from .context_headers import resolve_chunk_source
from .index_chunks import IndexChunkCatalog
from .jsonl_source import QaRecord
from .manifests import DatasetManifest
from .row_exclusions import ExcludedReason
from .settings import TrainingStage
from .source_statuses import (
    EVIDENCE_CONFIRMED_SOURCE_STATUSES,
    UNCONFIRMED_SOURCE_STATUSES,
    SourceCheck,
    SourceStatusCounts,
    SourceStatusRow,
)


def find_index_chunk_by_id(
    record: QaRecord, index_catalog: IndexChunkCatalog
) -> Chunk | None:
    if record.chunk_id is None:
        return None
    return index_catalog.chunks_by_id.get(record.chunk_id)


def is_same_chunk_text(index_chunk: Chunk, context: str) -> bool:
    return index_chunk.text.strip() == context.strip()


def find_index_chunk_with_same_text(
    source: str, context: str, index_catalog: IndexChunkCatalog
) -> Chunk | None:
    return next(
        (
            index_chunk
            for index_chunk in index_catalog.chunks_by_source.get(source, ())
            if is_same_chunk_text(index_chunk, context)
        ),
        None,
    )


def describe_unmatched_source_reason(
    record: QaRecord, source: str, index_catalog: IndexChunkCatalog | None
) -> str:
    if index_catalog is None:
        return (
            "색인 미지정(index_chunks_path 없음)이라 "
            f"source {source!r} 를 대조하지 못했다"
        )
    index_file_name = index_catalog.source_file.file_name
    if record.chunk_id is not None:
        return (
            f"chunk_id {record.chunk_id!r} 가 색인 {index_file_name} 에 없고 "
            f"source {source!r} 도 색인 source 목록에 없다"
        )
    return (
        f"source {source!r} 가 색인 {index_file_name} 의 source 목록에 없고 "
        "행에 chunk_id 도 없다"
    )


def build_unconfirmed_source_check(
    record: QaRecord, source: str, index_catalog: IndexChunkCatalog | None
) -> SourceCheck:
    return SourceCheck(
        status="row_unconfirmed"
        if record.source is not None
        else "derived_unconfirmed",
        source=source,
        unconfirmed_reason=describe_unmatched_source_reason(
            record, source, index_catalog
        ),
    )


def check_chunk_id_evidence(record: QaRecord, index_chunk: Chunk) -> SourceCheck:
    if is_same_chunk_text(index_chunk, record.context):
        return SourceCheck(
            status="index_chunk_id", source=index_chunk.source, index_chunk=index_chunk
        )
    return SourceCheck(
        status="index_chunk_conflict",
        source=index_chunk.source,
        unconfirmed_reason=(
            f"chunk_id {record.chunk_id!r} 가 가리키는 색인 청크"
            f"({index_chunk.source}) 본문이 행 지문과 다르다"
        ),
    )


def check_source_text_evidence(
    record: QaRecord, source: str, index_catalog: IndexChunkCatalog
) -> SourceCheck:
    same_text_chunk = find_index_chunk_with_same_text(
        source, record.context, index_catalog
    )
    if same_text_chunk is not None:
        return SourceCheck(
            status="index_chunk_text", source=source, index_chunk=same_text_chunk
        )
    return SourceCheck(
        status="index_file_name_only",
        source=source,
        unconfirmed_reason=(
            f"source {source!r} 는 색인 {index_catalog.source_file.file_name} 에 "
            "있지만 행 지문과 같은 청크가 없다"
        ),
    )


def check_record_source(
    record: QaRecord, index_catalog: IndexChunkCatalog | None
) -> SourceCheck | ExcludedReason:
    id_matched_chunk = (
        None if index_catalog is None else find_index_chunk_by_id(record, index_catalog)
    )
    if id_matched_chunk is not None:
        return check_chunk_id_evidence(record, id_matched_chunk)
    source = resolve_chunk_source(record)
    if isinstance(source, ExcludedReason):
        return source
    if index_catalog is None or source not in index_catalog.chunks_by_source:
        return build_unconfirmed_source_check(record, source, index_catalog)
    return check_source_text_evidence(record, source, index_catalog)


def find_stage_source_exclusion(
    source_check: SourceCheck, training_stage: TrainingStage
) -> ExcludedReason | None:
    if source_check.status == "index_chunk_conflict":
        return ExcludedReason(
            code="evidence_conflict",
            detail=(
                "색인 근거 청크와 행 지문이 충돌한다: "
                f"{source_check.unconfirmed_reason}"
            ),
        )
    if (
        training_stage != "final"
        or source_check.status in EVIDENCE_CONFIRMED_SOURCE_STATUSES
    ):
        return None
    return ExcludedReason(
        code="unconfirmed_source",
        detail=(
            "최종 학습은 색인에서 근거 청크를 확인한 행만 쓴다: "
            f"{source_check.unconfirmed_reason}"
        ),
    )


def keep_index_header_chunk_only_in_final(
    source_check: SourceCheck, training_stage: TrainingStage
) -> SourceCheck:
    if training_stage == "final":
        return source_check
    return dataclasses.replace(source_check, index_chunk=None)


def count_source_statuses(
    status_rows: Sequence[SourceStatusRow],
) -> SourceStatusCounts:
    statuses = [status_row["status"] for status_row in status_rows]
    return SourceStatusCounts(
        index_chunk_id=statuses.count("index_chunk_id"),
        index_chunk_text=statuses.count("index_chunk_text"),
        index_file_name_only=statuses.count("index_file_name_only"),
        index_chunk_conflict=statuses.count("index_chunk_conflict"),
        row_unconfirmed=statuses.count("row_unconfirmed"),
        derived_unconfirmed=statuses.count("derived_unconfirmed"),
    )


def count_included_unconfirmed_rows(status_rows: Sequence[SourceStatusRow]) -> int:
    return sum(
        status_row["included"] and status_row["status"] in UNCONFIRMED_SOURCE_STATUSES
        for status_row in status_rows
    )


def describe_unconfirmed_source_rows(dataset_manifest: DatasetManifest) -> str | None:
    unconfirmed_row_count = count_included_unconfirmed_rows(
        dataset_manifest.get("source_status_rows", [])
    )
    if not unconfirmed_row_count:
        return None
    return f"미확인 파일명 {unconfirmed_row_count}행"
