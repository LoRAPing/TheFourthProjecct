import dataclasses
from pathlib import Path

import pytest

from kant4.finetune.train.index_chunks import (
    IndexChunkCatalog,
    read_index_chunk_catalog,
)
from kant4.finetune.train.jsonl_source import QaRecord
from kant4.finetune.train.manifests import DatasetManifest
from kant4.finetune.train.row_exclusions import ExcludedReason
from kant4.finetune.train.settings import TrainingStage
from kant4.finetune.train.source_checks import (
    build_unconfirmed_source_check,
    check_chunk_id_evidence,
    check_record_source,
    check_source_text_evidence,
    count_included_unconfirmed_rows,
    count_source_statuses,
    describe_unconfirmed_source_rows,
    describe_unmatched_source_reason,
    find_index_chunk_by_id,
    find_index_chunk_with_same_text,
    find_stage_source_exclusion,
    is_same_chunk_text,
    keep_index_header_chunk_only_in_final,
)
from kant4.finetune.train.source_statuses import (
    SourceCheck,
    SourceStatus,
    SourceStatusRow,
)
from tests.finetune.train.conftest import build_index_chunk, write_index_chunks_file

INDEXED_SOURCE = "가나전자_주식소각결정.md"
INDEXED_CONTEXT = "### 1. 소각할 주식의 종류와 수\n- **보통주식 (주)**: 120,000"
TITLED_CHUNK = build_index_chunk(
    INDEXED_SOURCE, 2, INDEXED_CONTEXT, "1. 소각할 주식의 종류와 수", (4, 5)
)
OTHER_TEXT_CHUNK = build_index_chunk(INDEXED_SOURCE, 3, "### 2. 소각 예정 금액")
BASE_RECORD = QaRecord(
    context=INDEXED_CONTEXT,
    question="소각할 보통주식 수는?",
    reference_answer="120,000주입니다.",
    record_id="q-1",
    doc_id="90001",
    company="가나전자",
    doc_type="주식소각결정",
)
UNKNOWN_RECORD = dataclasses.replace(BASE_RECORD, doc_type="사업보고서")


@pytest.fixture
def index_catalog(tmp_path: Path) -> IndexChunkCatalog:
    return read_index_chunk_catalog(
        write_index_chunks_file(
            tmp_path / "findart.json", [OTHER_TEXT_CHUNK, TITLED_CHUNK]
        )
    )


def build_status_row(
    row_number: int, status: SourceStatus, included: bool
) -> SourceStatusRow:
    return SourceStatusRow(
        row_number=row_number, source=INDEXED_SOURCE, status=status, included=included
    )


def build_manifest_with_status_rows(
    status_rows: list[SourceStatusRow],
) -> DatasetManifest:
    return DatasetManifest(
        dataset_name="FinDartBench",
        dataset_source="davidkim205/FinDartBench",
        dataset_version=None,
        dataset_type="raw_test",
        source_path="x.jsonl",
        file_sha256="a" * 64,
        field_mapping={},
        training_examples_sha256="e" * 64,
        total_samples=len(status_rows),
        valid_samples=len(status_rows),
        excluded_samples=0,
        excluded_rows=[],
        required_fields=[],
        max_total_tokens=4096,
        source_status_rows=status_rows,
        created_at="2026-12-04T00:00:00+00:00",
    )


def test_find_index_chunk_by_id_needs_row_chunk_id_present_in_index(
    index_catalog: IndexChunkCatalog,
) -> None:
    assert find_index_chunk_by_id(BASE_RECORD, index_catalog) is None
    assert (
        find_index_chunk_by_id(
            dataclasses.replace(BASE_RECORD, chunk_id="가나전자_주식소각결정#2"),
            index_catalog,
        )
        == TITLED_CHUNK
    )
    assert (
        find_index_chunk_by_id(
            dataclasses.replace(BASE_RECORD, chunk_id="가나전자_주식소각결정#9"),
            index_catalog,
        )
        is None
    )


def test_find_index_chunk_with_same_text_compares_trimmed_text_in_same_source(
    index_catalog: IndexChunkCatalog,
) -> None:
    padded_context = f"\n  {INDEXED_CONTEXT}  \n"

    assert (
        find_index_chunk_with_same_text(INDEXED_SOURCE, padded_context, index_catalog)
        == TITLED_CHUNK
    )
    assert (
        find_index_chunk_with_same_text(INDEXED_SOURCE, "다른 지문", index_catalog)
        is None
    )
    assert (
        find_index_chunk_with_same_text("다른_문서.md", INDEXED_CONTEXT, index_catalog)
        is None
    )


def test_is_same_chunk_text_ignores_only_surrounding_whitespace() -> None:
    assert is_same_chunk_text(TITLED_CHUNK, f"\n  {INDEXED_CONTEXT}  \n")
    assert not is_same_chunk_text(
        TITLED_CHUNK, INDEXED_CONTEXT.replace("120,000", "12,000")
    )


def test_check_chunk_id_evidence_confirms_same_text_and_flags_other_text() -> None:
    record = dataclasses.replace(BASE_RECORD, chunk_id=TITLED_CHUNK.chunk_id)

    same_text_check = check_chunk_id_evidence(record, TITLED_CHUNK)
    other_text_check = check_chunk_id_evidence(record, OTHER_TEXT_CHUNK)

    assert same_text_check == SourceCheck(
        status="index_chunk_id", source=INDEXED_SOURCE, index_chunk=TITLED_CHUNK
    )
    assert other_text_check == SourceCheck(
        status="index_chunk_conflict",
        source=INDEXED_SOURCE,
        unconfirmed_reason=(
            f"chunk_id {TITLED_CHUNK.chunk_id!r} 가 가리키는 색인 청크"
            f"({INDEXED_SOURCE}) 본문이 행 지문과 다르다"
        ),
    )


def test_check_source_text_evidence_needs_same_text_chunk_in_source(
    index_catalog: IndexChunkCatalog,
) -> None:
    other_text_record = dataclasses.replace(BASE_RECORD, context="다른 지문")

    same_text_check = check_source_text_evidence(
        BASE_RECORD, INDEXED_SOURCE, index_catalog
    )
    file_name_only_check = check_source_text_evidence(
        other_text_record, INDEXED_SOURCE, index_catalog
    )

    assert same_text_check == SourceCheck(
        status="index_chunk_text", source=INDEXED_SOURCE, index_chunk=TITLED_CHUNK
    )
    assert file_name_only_check == SourceCheck(
        status="index_file_name_only",
        source=INDEXED_SOURCE,
        unconfirmed_reason=(
            f"source {INDEXED_SOURCE!r} 는 색인 findart.json 에 "
            "있지만 행 지문과 같은 청크가 없다"
        ),
    )


def test_check_record_source_records_rule_name_as_unconfirmed_without_index() -> None:
    derived_check = check_record_source(BASE_RECORD, None)
    row_check = check_record_source(
        dataclasses.replace(BASE_RECORD, source="다라해운_사업보고서.md"), None
    )

    assert isinstance(derived_check, SourceCheck)
    assert (derived_check.status, derived_check.source) == (
        "derived_unconfirmed",
        INDEXED_SOURCE,
    )
    assert derived_check.index_chunk is None
    assert derived_check.unconfirmed_reason is not None
    assert "색인 미지정" in derived_check.unconfirmed_reason
    assert isinstance(row_check, SourceCheck)
    assert (row_check.status, row_check.source) == (
        "row_unconfirmed",
        "다라해운_사업보고서.md",
    )


def test_check_record_source_uses_index_chunk_found_by_chunk_id(
    index_catalog: IndexChunkCatalog,
) -> None:
    record = dataclasses.replace(UNKNOWN_RECORD, chunk_id="가나전자_주식소각결정#2")

    source_check = check_record_source(record, index_catalog)

    assert source_check == SourceCheck(
        status="index_chunk_id", source=INDEXED_SOURCE, index_chunk=TITLED_CHUNK
    )


def test_check_record_source_confirms_source_and_reuses_chunk_with_same_text(
    index_catalog: IndexChunkCatalog,
) -> None:
    same_text_check = check_record_source(BASE_RECORD, index_catalog)
    other_text_check = check_record_source(
        dataclasses.replace(BASE_RECORD, context="소각 예정일은 7월 31일이다."),
        index_catalog,
    )

    assert same_text_check == SourceCheck(
        status="index_chunk_text", source=INDEXED_SOURCE, index_chunk=TITLED_CHUNK
    )
    assert isinstance(other_text_check, SourceCheck)
    assert (other_text_check.status, other_text_check.index_chunk) == (
        "index_file_name_only",
        None,
    )
    assert other_text_check.unconfirmed_reason == (
        f"source {INDEXED_SOURCE!r} 는 색인 findart.json 에 있지만 "
        "행 지문과 같은 청크가 없다"
    )


@pytest.mark.parametrize(
    "record",
    [
        dataclasses.replace(
            BASE_RECORD,
            company="다라해운",
            doc_type="사업보고서",
            context="당사는 해운업을 영위한다.",
            chunk_id="가나전자_주식소각결정#2",
        ),
        dataclasses.replace(
            BASE_RECORD,
            context="### 2. 소각 예정 금액",
            chunk_id="가나전자_주식소각결정#2",
        ),
    ],
)
def test_check_record_source_marks_chunk_id_with_other_text_as_conflict(
    index_catalog: IndexChunkCatalog, record: QaRecord
) -> None:
    source_check = check_record_source(record, index_catalog)

    assert isinstance(source_check, SourceCheck)
    assert (source_check.status, source_check.source, source_check.index_chunk) == (
        "index_chunk_conflict",
        INDEXED_SOURCE,
        None,
    )
    assert source_check.unconfirmed_reason == (
        "chunk_id '가나전자_주식소각결정#2' 가 가리키는 색인 청크"
        f"({INDEXED_SOURCE}) 본문이 행 지문과 다르다"
    )


@pytest.mark.parametrize(
    ("record", "expected_status", "expected_reason_parts"),
    [
        (
            UNKNOWN_RECORD,
            "derived_unconfirmed",
            ("'가나전자_사업보고서.md'", "findart.json", "chunk_id 도 없다"),
        ),
        (
            dataclasses.replace(UNKNOWN_RECORD, chunk_id="없는문서#0"),
            "derived_unconfirmed",
            ("chunk_id '없는문서#0'", "'가나전자_사업보고서.md'"),
        ),
        (
            dataclasses.replace(BASE_RECORD, source="사바물산_사업보고서.md"),
            "row_unconfirmed",
            ("'사바물산_사업보고서.md'",),
        ),
    ],
)
def test_check_record_source_explains_names_missing_from_index(
    index_catalog: IndexChunkCatalog,
    record: QaRecord,
    expected_status: SourceStatus,
    expected_reason_parts: tuple[str, ...],
) -> None:
    source_check = check_record_source(record, index_catalog)

    assert isinstance(source_check, SourceCheck)
    assert source_check.status == expected_status
    assert source_check.index_chunk is None
    assert source_check.unconfirmed_reason is not None
    for expected_part in expected_reason_parts:
        assert expected_part in source_check.unconfirmed_reason


@pytest.mark.parametrize(
    "record",
    [
        dataclasses.replace(
            BASE_RECORD, company=None, doc_type=None, chunk_id="가나전자_주식소각결정#2"
        ),
        dataclasses.replace(
            BASE_RECORD,
            doc_type="정정/주식소각결정",
            chunk_id="가나전자_주식소각결정#2",
        ),
        dataclasses.replace(
            BASE_RECORD, source="정정:보고서.txt", chunk_id="가나전자_주식소각결정#2"
        ),
    ],
)
def test_check_record_source_confirms_matching_chunk_id_without_file_name_check(
    index_catalog: IndexChunkCatalog, record: QaRecord
) -> None:
    source_check = check_record_source(record, index_catalog)

    assert source_check == SourceCheck(
        status="index_chunk_id", source=INDEXED_SOURCE, index_chunk=TITLED_CHUNK
    )


@pytest.mark.parametrize(
    ("record", "expected_detail_part"),
    [
        (
            dataclasses.replace(
                BASE_RECORD, doc_type="정정/주식소각결정", chunk_id="없는문서#0"
            ),
            "경로 구분자",
        ),
        (
            dataclasses.replace(BASE_RECORD, doc_type="정정/주식소각결정"),
            "경로 구분자",
        ),
        (
            dataclasses.replace(
                BASE_RECORD, company=None, doc_type=None, chunk_id="없는문서#0"
            ),
            "빈 값",
        ),
    ],
)
def test_check_record_source_applies_file_name_check_without_matching_chunk_id(
    index_catalog: IndexChunkCatalog, record: QaRecord, expected_detail_part: str
) -> None:
    excluded = check_record_source(record, index_catalog)

    assert isinstance(excluded, ExcludedReason)
    assert excluded.code == "unconfirmed_source"
    assert expected_detail_part in excluded.detail


def test_check_record_source_applies_file_name_check_without_index() -> None:
    record = dataclasses.replace(
        BASE_RECORD, company=None, doc_type=None, chunk_id="가나전자_주식소각결정#2"
    )

    excluded = check_record_source(record, None)

    assert isinstance(excluded, ExcludedReason)
    assert "빈 값" in excluded.detail


def test_describe_unmatched_source_reason_and_unconfirmed_check_follow_row_source(
    index_catalog: IndexChunkCatalog,
) -> None:
    assert "색인 미지정" in describe_unmatched_source_reason(
        BASE_RECORD, INDEXED_SOURCE, None
    )
    assert build_unconfirmed_source_check(
        dataclasses.replace(BASE_RECORD, source="a.md"), "a.md", index_catalog
    ).status == ("row_unconfirmed")


@pytest.mark.parametrize(
    ("status", "training_stage", "expected_code"),
    [
        ("derived_unconfirmed", "smoke", None),
        ("row_unconfirmed", "smoke", None),
        ("index_file_name_only", "smoke", None),
        ("index_chunk_text", "smoke", None),
        ("index_chunk_id", "smoke", None),
        ("index_chunk_conflict", "smoke", "evidence_conflict"),
        ("derived_unconfirmed", "final", "unconfirmed_source"),
        ("row_unconfirmed", "final", "unconfirmed_source"),
        ("index_file_name_only", "final", "unconfirmed_source"),
        ("index_chunk_text", "final", None),
        ("index_chunk_id", "final", None),
        ("index_chunk_conflict", "final", "evidence_conflict"),
    ],
)
def test_find_stage_source_exclusion_keeps_only_evidence_chunks_in_final(
    status: SourceStatus, training_stage: TrainingStage, expected_code: str | None
) -> None:
    source_check = SourceCheck(
        status=status,
        source=INDEXED_SOURCE,
        unconfirmed_reason="source 가 색인에 없다",
    )

    exclusion = find_stage_source_exclusion(source_check, training_stage)

    if expected_code is None:
        assert exclusion is None
    else:
        assert exclusion is not None
        assert exclusion.code == expected_code
        assert exclusion.detail.endswith("source 가 색인에 없다")


@pytest.mark.parametrize(
    ("training_stage", "expected_index_chunk"),
    [("smoke", None), ("final", TITLED_CHUNK)],
)
def test_keep_index_header_chunk_only_in_final_drops_chunk_in_smoke(
    training_stage: TrainingStage, expected_index_chunk: object
) -> None:
    source_check = SourceCheck(
        status="index_chunk_id", source=INDEXED_SOURCE, index_chunk=TITLED_CHUNK
    )

    kept_check = keep_index_header_chunk_only_in_final(source_check, training_stage)

    assert kept_check.index_chunk == expected_index_chunk
    assert (kept_check.status, kept_check.source) == ("index_chunk_id", INDEXED_SOURCE)


def test_count_source_statuses_and_included_unconfirmed_rows() -> None:
    status_rows = [
        build_status_row(1, "index_chunk_text", True),
        build_status_row(2, "derived_unconfirmed", True),
        build_status_row(3, "derived_unconfirmed", False),
        build_status_row(4, "index_file_name_only", True),
        build_status_row(5, "index_chunk_conflict", False),
    ]

    assert count_source_statuses(status_rows) == {
        "index_chunk_id": 0,
        "index_chunk_text": 1,
        "index_file_name_only": 1,
        "index_chunk_conflict": 1,
        "row_unconfirmed": 0,
        "derived_unconfirmed": 2,
    }
    assert count_included_unconfirmed_rows(status_rows) == 1


def test_describe_unconfirmed_source_rows_counts_trained_unconfirmed_rows() -> None:
    unconfirmed_manifest = build_manifest_with_status_rows(
        [
            build_status_row(1, "derived_unconfirmed", True),
            build_status_row(2, "row_unconfirmed", True),
            build_status_row(3, "derived_unconfirmed", False),
            build_status_row(4, "index_file_name_only", True),
        ]
    )
    confirmed_manifest = build_manifest_with_status_rows(
        [build_status_row(4, "index_chunk_id", True)]
    )
    previous_manifest = build_manifest_with_status_rows([])
    del previous_manifest["source_status_rows"]

    assert describe_unconfirmed_source_rows(unconfirmed_manifest) == "미확인 파일명 2행"
    assert describe_unconfirmed_source_rows(confirmed_manifest) is None
    assert describe_unconfirmed_source_rows(previous_manifest) is None
