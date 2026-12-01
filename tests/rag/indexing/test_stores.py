from collections.abc import Callable
from pathlib import Path

import pytest

from kant4.rag.indexing import IndexStore, InMemoryIndexStore, JsonFileIndexStore
from kant4.shared_model.errors import IndexNotReadyError, IngestError
from kant4.shared_model.types import IndexManifest
from tests.rag.builders import (
    FIXTURE_INDEX_NAME,
    STORE_CHUNKS,
    STORE_VECTORS,
    build_chunk,
)
from tests.rag.indexing.qdrant_builders import build_memory_qdrant_store
from tests.shared_model.factories import build_index_manifest

StoreFactory = Callable[[Path], IndexStore]

CHUNKS = STORE_CHUNKS
VECTORS = STORE_VECTORS


def create_memory_store(directory: Path) -> IndexStore:
    return InMemoryIndexStore()


def create_json_store(directory: Path) -> IndexStore:
    return JsonFileIndexStore(directory)


def create_qdrant_store(directory: Path) -> IndexStore:
    return build_memory_qdrant_store()


@pytest.fixture(
    params=[create_memory_store, create_json_store, create_qdrant_store],
    ids=["memory", "json", "qdrant"],
)
def store(request: pytest.FixtureRequest, tmp_path: Path) -> IndexStore:
    create_store: StoreFactory = request.param
    return create_store(tmp_path / "index")


def build_manifest(index_name: str = FIXTURE_INDEX_NAME) -> IndexManifest:
    return build_index_manifest().model_copy(update={"index_name": index_name})


def test_stores_conform_to_index_store_protocol(store: IndexStore) -> None:
    assert isinstance(store, IndexStore)


def test_read_manifest_returns_none_before_anything_is_written(
    store: IndexStore,
) -> None:
    assert store.read_manifest(FIXTURE_INDEX_NAME) is None


def test_read_manifest_returns_none_when_only_chunks_are_written(
    store: IndexStore,
) -> None:
    store.write_chunks(FIXTURE_INDEX_NAME, CHUNKS, VECTORS)
    assert store.read_manifest(FIXTURE_INDEX_NAME) is None


def test_write_manifest_then_read_manifest_returns_same_manifest(
    store: IndexStore,
) -> None:
    store.write_chunks(FIXTURE_INDEX_NAME, CHUNKS, VECTORS)
    manifest = build_manifest()
    store.write_manifest(manifest)
    assert store.read_manifest(FIXTURE_INDEX_NAME) == manifest


def test_write_manifest_requires_chunks_written_first(store: IndexStore) -> None:
    with pytest.raises(IngestError, match="청크를 쓰기 전"):
        store.write_manifest(build_manifest())


def test_write_chunks_again_drops_the_previous_manifest(store: IndexStore) -> None:
    store.write_chunks(FIXTURE_INDEX_NAME, CHUNKS, VECTORS)
    store.write_manifest(build_manifest())
    store.write_chunks(FIXTURE_INDEX_NAME, CHUNKS[:1], VECTORS[:1])
    assert store.read_manifest(FIXTURE_INDEX_NAME) is None


def test_write_chunks_replaces_previous_chunks(store: IndexStore) -> None:
    store.write_chunks(FIXTURE_INDEX_NAME, CHUNKS, VECTORS)
    store.write_chunks(FIXTURE_INDEX_NAME, CHUNKS[:1], VECTORS[:1])
    ranked = store.search_by_vector(FIXTURE_INDEX_NAME, [0.0, 1.0], 10)
    assert [item.chunk.chunk_id for item in ranked] == ["doc-a#0"]


def test_write_chunks_rejects_mismatched_vector_count(store: IndexStore) -> None:
    with pytest.raises(IngestError):
        store.write_chunks(FIXTURE_INDEX_NAME, CHUNKS, VECTORS[:1])


def test_search_by_vector_returns_nearest_chunk_first(store: IndexStore) -> None:
    store.write_chunks(FIXTURE_INDEX_NAME, CHUNKS, VECTORS)
    ranked = store.search_by_vector(FIXTURE_INDEX_NAME, [0.1, 0.9], 10)
    assert [item.chunk.chunk_id for item in ranked] == ["doc-b#0", "doc-a#0"]
    assert [item.rank for item in ranked] == [1, 2]


def test_search_by_vector_breaks_score_ties_by_chunk_id(store: IndexStore) -> None:
    chunks = [build_chunk(f"doc-{name}#0", f"본문 {name}") for name in "cab"]
    store.write_chunks(FIXTURE_INDEX_NAME, chunks, [[1.0, 0.0]] * len(chunks))
    ranked = store.search_by_vector(FIXTURE_INDEX_NAME, [1.0, 0.0], 10)
    assert [item.chunk.chunk_id for item in ranked] == ["doc-a#0", "doc-b#0", "doc-c#0"]
    assert [item.rank for item in ranked] == [1, 2, 3]


def test_search_by_keywords_breaks_score_ties_by_chunk_id(store: IndexStore) -> None:
    chunks = [build_chunk(f"doc-{name}#0", "주식 소각") for name in "cab"]
    store.write_chunks(FIXTURE_INDEX_NAME, chunks, [[1.0, 0.0]] * len(chunks))
    ranked = store.search_by_keywords(FIXTURE_INDEX_NAME, "소각", 10)
    assert [item.chunk.chunk_id for item in ranked] == ["doc-a#0", "doc-b#0", "doc-c#0"]


def test_write_chunks_again_replaces_previous_keyword_matches(
    store: IndexStore,
) -> None:
    store.write_chunks(FIXTURE_INDEX_NAME, CHUNKS, VECTORS)
    assert store.search_by_keywords(FIXTURE_INDEX_NAME, "소각", 10)
    store.write_chunks(FIXTURE_INDEX_NAME, CHUNKS[1:], VECTORS[1:])
    assert store.search_by_keywords(FIXTURE_INDEX_NAME, "소각", 10) == []
    ranked = store.search_by_keywords(FIXTURE_INDEX_NAME, "보고서", 10)
    assert [item.chunk.chunk_id for item in ranked] == ["doc-b#0"]


def test_search_by_keywords_returns_chunks_with_matching_words(
    store: IndexStore,
) -> None:
    store.write_chunks(FIXTURE_INDEX_NAME, CHUNKS, VECTORS)
    ranked = store.search_by_keywords(FIXTURE_INDEX_NAME, "소각 결정", 10)
    assert [item.chunk.chunk_id for item in ranked] == ["doc-a#0"]


def test_search_returns_empty_result_for_index_without_chunks(
    store: IndexStore,
) -> None:
    store.write_chunks(FIXTURE_INDEX_NAME, [], [])
    assert store.search_by_vector(FIXTURE_INDEX_NAME, [1.0, 0.0], 5) == []
    assert store.search_by_keywords(FIXTURE_INDEX_NAME, "주식", 5) == []


def test_search_raises_index_not_ready_for_unknown_index(store: IndexStore) -> None:
    with pytest.raises(IndexNotReadyError):
        store.search_by_vector("unknown", [1.0, 0.0], 5)
    with pytest.raises(IndexNotReadyError):
        store.search_by_keywords("unknown", "주식", 5)


def test_stores_keep_indexes_with_different_names_apart(store: IndexStore) -> None:
    store.write_chunks("index-a", CHUNKS[:1], VECTORS[:1])
    store.write_chunks("index-b", CHUNKS[1:], VECTORS[1:])
    ranked = store.search_by_vector("index-a", [1.0, 0.0], 10)
    assert [item.chunk.chunk_id for item in ranked] == ["doc-a#0"]
