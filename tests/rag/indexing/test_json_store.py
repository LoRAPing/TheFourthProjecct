from pathlib import Path

import pytest

from kant4.rag.indexing import JsonFileIndexStore
from kant4.shared_model.errors import (
    IndexNotReadyError,
    IngestError,
    InvalidInputError,
)
from tests.rag.builders import (
    FIXTURE_INDEX_NAME,
    STORE_CHUNKS,
    STORE_VECTORS,
    build_named_index_manifest,
    write_index_with_default_manifest,
)

CHUNKS = STORE_CHUNKS
VECTORS = STORE_VECTORS


def test_write_index_creates_one_json_file_named_after_the_index(
    tmp_path: Path,
) -> None:
    store = JsonFileIndexStore(tmp_path / "index")
    write_index_with_default_manifest(store, FIXTURE_INDEX_NAME, CHUNKS, VECTORS)
    assert [path.name for path in (tmp_path / "index").iterdir()] == [
        f"{FIXTURE_INDEX_NAME}.json"
    ]


def test_new_store_instance_reads_what_another_instance_wrote(tmp_path: Path) -> None:
    writer = JsonFileIndexStore(tmp_path)
    manifest = build_named_index_manifest()
    writer.write_index(FIXTURE_INDEX_NAME, CHUNKS, VECTORS, manifest)
    reader = JsonFileIndexStore(tmp_path)
    assert reader.read_manifest(FIXTURE_INDEX_NAME) == manifest
    ranked = reader.search_by_vector(FIXTURE_INDEX_NAME, [1.0, 0.0], 10)
    assert [item.chunk.chunk_id for item in ranked] == ["doc-a#0", "doc-b#0"]
    assert (
        reader.search_by_keywords(FIXTURE_INDEX_NAME, "매출", 10)[0].chunk
        == (CHUNKS[1])
    )


def test_write_index_leaves_no_temporary_file_behind(tmp_path: Path) -> None:
    store = JsonFileIndexStore(tmp_path)
    write_index_with_default_manifest(store, FIXTURE_INDEX_NAME, CHUNKS, VECTORS)
    assert [path.suffix for path in tmp_path.iterdir()] == [".json"]


def test_read_manifest_raises_index_not_ready_for_corrupt_file(tmp_path: Path) -> None:
    (tmp_path / f"{FIXTURE_INDEX_NAME}.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(IndexNotReadyError, match="색인 파일을 읽지 못했다"):
        JsonFileIndexStore(tmp_path).read_manifest(FIXTURE_INDEX_NAME)


def test_read_manifest_raises_index_not_ready_for_file_that_is_not_utf8(
    tmp_path: Path,
) -> None:
    (tmp_path / f"{FIXTURE_INDEX_NAME}.json").write_bytes(b"\xff\xfe\x80 broken")
    with pytest.raises(IndexNotReadyError, match="색인 파일을 읽지 못했다"):
        JsonFileIndexStore(tmp_path).read_manifest(FIXTURE_INDEX_NAME)


def test_write_index_keeps_previous_file_when_temporary_file_cannot_be_written(
    tmp_path: Path,
) -> None:
    store = JsonFileIndexStore(tmp_path)
    write_index_with_default_manifest(store, FIXTURE_INDEX_NAME, CHUNKS, VECTORS)
    index_path = tmp_path / f"{FIXTURE_INDEX_NAME}.json"
    previous_bytes = index_path.read_bytes()
    (tmp_path / f"{FIXTURE_INDEX_NAME}.json.tmp").mkdir()
    with pytest.raises(IngestError, match="색인 파일을 쓰지 못했다"):
        write_index_with_default_manifest(
            store, FIXTURE_INDEX_NAME, CHUNKS[:1], VECTORS[:1]
        )
    assert index_path.read_bytes() == previous_bytes


def test_search_raises_index_not_ready_for_file_with_unexpected_shape(
    tmp_path: Path,
) -> None:
    (tmp_path / f"{FIXTURE_INDEX_NAME}.json").write_text(
        '{"unexpected": 1}', encoding="utf-8"
    )
    with pytest.raises(IndexNotReadyError):
        JsonFileIndexStore(tmp_path).search_by_vector(FIXTURE_INDEX_NAME, [1.0], 1)


@pytest.mark.parametrize("bad_name", ["../escape", "a/b", ".hidden", "", "공백 있음"])
def test_store_rejects_index_names_that_could_leave_the_folder(
    tmp_path: Path, bad_name: str
) -> None:
    store = JsonFileIndexStore(tmp_path)
    with pytest.raises(InvalidInputError, match="색인 이름"):
        write_index_with_default_manifest(store, bad_name, CHUNKS, VECTORS)
    with pytest.raises(InvalidInputError, match="색인 이름"):
        store.read_manifest(bad_name)


def test_store_creates_missing_index_folder_on_first_write(tmp_path: Path) -> None:
    index_directory = tmp_path / "nested" / "index"
    write_index_with_default_manifest(
        JsonFileIndexStore(index_directory), FIXTURE_INDEX_NAME, CHUNKS, VECTORS
    )
    assert (index_directory / f"{FIXTURE_INDEX_NAME}.json").is_file()


def test_write_index_removes_the_temporary_file_when_the_replace_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = JsonFileIndexStore(tmp_path)
    write_index_with_default_manifest(store, FIXTURE_INDEX_NAME, CHUNKS, VECTORS)

    def fail_to_replace(source: Path, destination: Path) -> None:
        raise PermissionError("locked")

    monkeypatch.setattr("kant4.rag.indexing.json_store.os.replace", fail_to_replace)
    with pytest.raises(IngestError, match="색인 파일을 쓰지 못했다"):
        write_index_with_default_manifest(
            store, FIXTURE_INDEX_NAME, CHUNKS[:1], VECTORS[:1]
        )
    assert [path.name for path in tmp_path.iterdir()] == [f"{FIXTURE_INDEX_NAME}.json"]
