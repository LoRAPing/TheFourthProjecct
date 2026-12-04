import hashlib
from pathlib import Path

import pytest

from kant4.finetune.train.index_chunks import (
    IndexChunksFile,
    IndexChunksReadError,
    group_chunks_by_source,
    load_index_chunk_catalog,
    parse_stored_index_chunks,
    read_index_chunk_catalog,
    read_index_file_bytes,
    read_index_file_sha256,
)
from kant4.finetune.train.settings import SftRunSettings
from tests.finetune.train.conftest import build_index_chunk, write_index_chunks_file

FIRST_SOURCE = "가나전자_사업보고서.md"
SECOND_SOURCE = "다라해운_사업보고서.md"
INDEX_CHUNKS = (
    build_index_chunk(
        FIRST_SOURCE, 0, "# 가나전자 | 사업보고서", "가나전자 | 사업보고서"
    ),
    build_index_chunk(SECOND_SOURCE, 0, "당사는 해운업을 영위한다."),
    build_index_chunk(
        FIRST_SOURCE, 1, "### 가. 매출\n매출은 10억원이다.", "가. 매출", (3,)
    ),
)


def test_read_index_chunk_catalog_keeps_chunks_and_hashes_the_stored_index_file(
    tmp_path: Path,
) -> None:
    index_path = write_index_chunks_file(tmp_path / "findart.json", INDEX_CHUNKS)

    catalog = read_index_chunk_catalog(index_path)

    assert catalog.source_file == IndexChunksFile(
        path=str(index_path),
        file_name="findart.json",
        file_sha256=hashlib.sha256(index_path.read_bytes()).hexdigest(),
        chunk_count=3,
    )
    assert list(catalog.chunks_by_id) == [
        "가나전자_사업보고서#0",
        "다라해운_사업보고서#0",
        "가나전자_사업보고서#1",
    ]
    assert catalog.chunks_by_id["가나전자_사업보고서#1"] == INDEX_CHUNKS[2]
    assert catalog.chunks_by_source[FIRST_SOURCE] == (
        INDEX_CHUNKS[0],
        INDEX_CHUNKS[2],
    )


def test_group_chunks_by_source_keeps_index_order_within_each_source() -> None:
    assert group_chunks_by_source(INDEX_CHUNKS) == {
        FIRST_SOURCE: (INDEX_CHUNKS[0], INDEX_CHUNKS[2]),
        SECOND_SOURCE: (INDEX_CHUNKS[1],),
    }


def test_read_index_file_bytes_names_the_missing_file(tmp_path: Path) -> None:
    missing_path = tmp_path / "없는색인.json"

    with pytest.raises(IndexChunksReadError, match="색인 JSON 파일을 열지 못했다"):
        read_index_file_bytes(missing_path)


@pytest.mark.parametrize(
    "index_bytes",
    [
        b"{broken",
        b'{"chunks": []}',
        b'{"manifest": null, "chunks": [{"chunk_id": ""}], "vectors": []}',
    ],
)
def test_parse_stored_index_chunks_rejects_files_that_are_not_stored_index(
    tmp_path: Path, index_bytes: bytes
) -> None:
    with pytest.raises(IndexChunksReadError, match="StoredIndex 와 다르다"):
        parse_stored_index_chunks(index_bytes, tmp_path / "broken.json")


def test_load_index_chunk_catalog_reads_only_the_configured_index(
    tmp_path: Path,
) -> None:
    index_path = write_index_chunks_file(tmp_path / "findart.json", INDEX_CHUNKS)
    without_index = SftRunSettings(dataset_path="x.jsonl", dataset_type="curated")
    with_index = SftRunSettings(
        dataset_path="x.jsonl",
        dataset_type="curated",
        index_chunks_path=str(index_path),
    )

    configured_catalog = load_index_chunk_catalog(with_index)

    assert load_index_chunk_catalog(without_index) is None
    assert configured_catalog is not None
    assert configured_catalog.source_file.chunk_count == len(INDEX_CHUNKS)


def test_read_index_file_sha256_hashes_current_bytes_and_names_missing_file(
    tmp_path: Path,
) -> None:
    index_path = write_index_chunks_file(tmp_path / "findart.json", INDEX_CHUNKS)

    assert (
        read_index_file_sha256(index_path)
        == hashlib.sha256(index_path.read_bytes()).hexdigest()
    )
    with pytest.raises(IndexChunksReadError, match="없는색인"):
        read_index_file_sha256(tmp_path / "없는색인.json")
