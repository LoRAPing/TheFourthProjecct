from collections.abc import Sequence

from kant4.shared_model.types import Chunk

from .context_headers import resolve_chunk_source
from .index_chunks import IndexChunkCatalog
from .jsonl_source import QaRecord
from .manifests import DatasetManifest
from .row_exclusions import ExcludedReason
from .settings import TrainingStage
from .source_statuses import (
    INDEX_CONFIRMED_SOURCE_STATUSES,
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


def find_index_chunk_with_same_text(
    source: str, context: str, index_catalog: IndexChunkCatalog
) -> Chunk | None:
    trimmed_context = context.strip()
    return next(
        (
            index_chunk
            for index_chunk in index_catalog.chunks_by_source.get(source, ())
            if index_chunk.text.strip() == trimmed_context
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


def check_record_source(
    record: QaRecord, index_catalog: IndexChunkCatalog | None
) -> SourceCheck | ExcludedReason:
    id_matched_chunk = (
        None if index_catalog is None else find_index_chunk_by_id(record, index_catalog)
    )
    if id_matched_chunk is not None:
        return SourceCheck(
            status="index_chunk_id",
            source=id_matched_chunk.source,
            index_chunk=id_matched_chunk,
        )
    source = resolve_chunk_source(record)
    if isinstance(source, ExcludedReason):
        return source
    if index_catalog is None:
        return build_unconfirmed_source_check(record, source, None)
    if source in index_catalog.chunks_by_source:
        return SourceCheck(
            status="index_source",
            source=source,
            index_chunk=find_index_chunk_with_same_text(
                source, record.context, index_catalog
            ),
        )
    return build_unconfirmed_source_check(record, source, index_catalog)


def find_stage_source_exclusion(
    source_check: SourceCheck, training_stage: TrainingStage
) -> ExcludedReason | None:
    if (
        training_stage != "final"
        or source_check.status in INDEX_CONFIRMED_SOURCE_STATUSES
    ):
        return None
    return ExcludedReason(
        code="unconfirmed_source",
        detail=(
            "최종 학습은 색인에서 확인한 출처만 쓴다: "
            f"{source_check.unconfirmed_reason}"
        ),
    )


def count_source_statuses(
    status_rows: Sequence[SourceStatusRow],
) -> SourceStatusCounts:
    statuses = [status_row["status"] for status_row in status_rows]
    return SourceStatusCounts(
        index_chunk_id=statuses.count("index_chunk_id"),
        index_source=statuses.count("index_source"),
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
