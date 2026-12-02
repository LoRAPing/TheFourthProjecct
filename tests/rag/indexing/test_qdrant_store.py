import logging
import uuid

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from kant4.rag.indexing import (
    IndexStore,
    QdrantChunkPayloadError,
    QdrantIndexCollectionMissingError,
    QdrantIndexStore,
    QdrantManifestPayloadError,
    QdrantVectorSearchError,
)
from kant4.rag.indexing.qdrant_payload import UPSERT_BATCH_SIZE
from kant4.rag.indexing.qdrant_store import SCROLL_PAGE_SIZE
from kant4.shared_model.errors import (
    IndexNotReadyError,
    IngestError,
    InvalidInputError,
    RetrievalError,
)
from kant4.shared_model.types import Chunk
from tests.rag.builders import (
    FIXTURE_INDEX_NAME,
    STORE_CHUNKS,
    STORE_VECTORS,
    build_chunk,
    write_index_with_default_manifest,
)
from tests.rag.indexing.qdrant_builders import (
    build_client_failure,
    build_identical_vectors,
    build_memory_qdrant_client,
    build_memory_qdrant_store,
    build_numbered_chunks,
    build_rejected_response,
    collect_collection_names,
    find_physical_name,
    make_client_method_fail,
    spy_on_client_method,
)
from tests.shared_model.factories import build_index_manifest

MANIFEST_POINT_ID = 1
MULTI_BATCH_CHUNK_COUNT = UPSERT_BATCH_SIZE + 44
MULTI_PAGE_CHUNK_COUNT = SCROLL_PAGE_SIZE + 88
EXPECTED_SCROLL_PAGE_COUNT = 2


@pytest.fixture
def client() -> QdrantClient:
    return build_memory_qdrant_client()


@pytest.fixture
def store(client: QdrantClient) -> QdrantIndexStore:
    return build_memory_qdrant_store(client)


def write_fixture_index(store: IndexStore) -> None:
    write_index_with_default_manifest(
        store, FIXTURE_INDEX_NAME, STORE_CHUNKS, STORE_VECTORS
    )


def find_manifest_collection_name(client: QdrantClient) -> str:
    return f"{find_physical_name(client, FIXTURE_INDEX_NAME)}__manifest"


def collect_warning_messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
    ]


def test_write_index_serves_a_built_collection_under_the_index_name_alias(
    store: QdrantIndexStore, client: QdrantClient
) -> None:
    write_index_with_default_manifest(
        store, FIXTURE_INDEX_NAME, STORE_CHUNKS, STORE_VECTORS
    )
    physical_name = find_physical_name(client, FIXTURE_INDEX_NAME)
    assert collect_collection_names(client) == {
        physical_name,
        f"{physical_name}__manifest",
    }
    assert physical_name.startswith(f"{FIXTURE_INDEX_NAME}__build_")
    assert client.count(FIXTURE_INDEX_NAME).count == len(STORE_CHUNKS)


def test_write_index_stores_cosine_collection_with_the_vector_dimension(
    store: QdrantIndexStore, client: QdrantClient
) -> None:
    write_index_with_default_manifest(
        store, FIXTURE_INDEX_NAME, STORE_CHUNKS, STORE_VECTORS
    )
    vectors_config = client.get_collection(FIXTURE_INDEX_NAME).config.params.vectors
    assert isinstance(vectors_config, VectorParams)
    assert vectors_config.size == len(STORE_VECTORS[0])
    assert vectors_config.distance is Distance.COSINE


def test_write_index_stores_chunk_payload_under_uuid5_point_id(
    store: QdrantIndexStore, client: QdrantClient
) -> None:
    write_index_with_default_manifest(
        store, FIXTURE_INDEX_NAME, STORE_CHUNKS, STORE_VECTORS
    )
    chunk = STORE_CHUNKS[0]
    expected_point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.chunk_id))
    records = client.retrieve(FIXTURE_INDEX_NAME, ids=[expected_point_id])
    assert [record.payload for record in records] == [chunk.model_dump(mode="json")]


def test_write_index_keeps_point_ids_stable_across_rebuilds(
    store: QdrantIndexStore, client: QdrantClient
) -> None:
    write_index_with_default_manifest(
        store, FIXTURE_INDEX_NAME, STORE_CHUNKS, STORE_VECTORS
    )
    first_ids = {record.id for record in client.scroll(FIXTURE_INDEX_NAME, limit=10)[0]}
    write_index_with_default_manifest(
        store, FIXTURE_INDEX_NAME, STORE_CHUNKS, STORE_VECTORS
    )
    second_ids = {
        record.id for record in client.scroll(FIXTURE_INDEX_NAME, limit=10)[0]
    }
    assert first_ids == second_ids


def test_write_index_upserts_in_batches_of_the_batch_size(
    store: QdrantIndexStore,
    client: QdrantClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upsert_spy = spy_on_client_method(monkeypatch, client, "upsert")
    chunks = build_numbered_chunks(MULTI_BATCH_CHUNK_COUNT)
    write_index_with_default_manifest(
        store, FIXTURE_INDEX_NAME, chunks, build_identical_vectors(len(chunks))
    )
    batch_sizes = [
        len(call.kwargs["points"])
        for call in upsert_spy.call_args_list
        if not call.args[0].endswith("__manifest")
    ]
    assert batch_sizes == [
        UPSERT_BATCH_SIZE,
        MULTI_BATCH_CHUNK_COUNT - UPSERT_BATCH_SIZE,
    ]
    assert client.count(FIXTURE_INDEX_NAME).count == MULTI_BATCH_CHUNK_COUNT


def test_write_index_with_empty_lists_creates_an_empty_collection(
    store: QdrantIndexStore, client: QdrantClient
) -> None:
    write_index_with_default_manifest(store, FIXTURE_INDEX_NAME, [], [])
    assert len(collect_collection_names(client)) == len(("chunks", "manifest"))
    assert client.count(FIXTURE_INDEX_NAME).count == 0


def test_write_index_rejects_vectors_with_different_dimensions(
    store: QdrantIndexStore, client: QdrantClient
) -> None:
    with pytest.raises(IngestError, match="차원"):
        write_index_with_default_manifest(
            store, FIXTURE_INDEX_NAME, STORE_CHUNKS, [[1.0, 0.0], [1.0]]
        )
    assert collect_collection_names(client) == set()


def test_write_index_rejects_mismatched_counts_before_touching_qdrant(
    store: QdrantIndexStore,
) -> None:
    write_fixture_index(store)
    with pytest.raises(IngestError, match="청크 수와 벡터 수"):
        write_index_with_default_manifest(
            store, FIXTURE_INDEX_NAME, STORE_CHUNKS, STORE_VECTORS[:1]
        )
    assert store.read_manifest(FIXTURE_INDEX_NAME) is not None


def test_write_index_stores_one_manifest_point_in_a_separate_collection(
    store: QdrantIndexStore, client: QdrantClient
) -> None:
    write_fixture_index(store)
    physical_name = find_physical_name(client, FIXTURE_INDEX_NAME)
    manifest_collection_name = f"{physical_name}__manifest"
    assert collect_collection_names(client) == {physical_name, manifest_collection_name}
    assert client.count(manifest_collection_name).count == 1
    assert client.count(FIXTURE_INDEX_NAME).count == len(STORE_CHUNKS)
    records = client.retrieve(manifest_collection_name, ids=[MANIFEST_POINT_ID])
    assert [record.id for record in records] == [MANIFEST_POINT_ID]


def test_write_index_twice_serves_the_newer_manifest_from_a_single_point(
    store: QdrantIndexStore, client: QdrantClient
) -> None:
    write_fixture_index(store)
    newer_manifest = build_index_manifest().model_copy(
        update={"index_name": FIXTURE_INDEX_NAME, "fingerprint": "fingerprint-2"}
    )
    store.write_index(FIXTURE_INDEX_NAME, STORE_CHUNKS, STORE_VECTORS, newer_manifest)
    assert client.count(find_manifest_collection_name(client)).count == 1
    assert store.read_manifest(FIXTURE_INDEX_NAME) == newer_manifest


def test_write_index_again_deletes_the_replaced_collection_and_its_manifest(
    store: QdrantIndexStore, client: QdrantClient
) -> None:
    write_fixture_index(store)
    write_index_with_default_manifest(
        store, FIXTURE_INDEX_NAME, STORE_CHUNKS[:1], STORE_VECTORS[:1]
    )
    physical_name = find_physical_name(client, FIXTURE_INDEX_NAME)
    assert collect_collection_names(client) == {
        physical_name,
        f"{physical_name}__manifest",
    }


def test_read_manifest_returns_none_when_the_chunk_collection_was_removed(
    store: QdrantIndexStore, client: QdrantClient
) -> None:
    write_fixture_index(store)
    client.delete_collection(find_physical_name(client, FIXTURE_INDEX_NAME))
    assert store.read_manifest(FIXTURE_INDEX_NAME) is None


def test_read_manifest_raises_named_error_when_manifest_payload_is_broken(
    store: QdrantIndexStore, client: QdrantClient, caplog: pytest.LogCaptureFixture
) -> None:
    write_fixture_index(store)
    client.upsert(
        find_manifest_collection_name(client),
        points=[
            PointStruct(id=MANIFEST_POINT_ID, vector=[0.0], payload={"manifest": {}})
        ],
    )
    caplog.set_level(logging.WARNING)
    with pytest.raises(QdrantManifestPayloadError) as raised:
        store.read_manifest(FIXTURE_INDEX_NAME)
    assert isinstance(raised.value, IndexNotReadyError)
    assert raised.value.__cause__ is not None
    assert "QdrantManifestPayloadError" in collect_warning_messages(caplog)[0]


def test_read_manifest_returns_none_when_manifest_point_is_missing(
    store: QdrantIndexStore, client: QdrantClient
) -> None:
    write_fixture_index(store)
    client.delete(
        find_manifest_collection_name(client), points_selector=[MANIFEST_POINT_ID]
    )
    assert store.read_manifest(FIXTURE_INDEX_NAME) is None


def test_search_by_vector_breaks_score_ties_by_chunk_id(
    store: QdrantIndexStore,
) -> None:
    chunks = [build_chunk(f"doc-{name}#0", f"본문 {name}") for name in "cab"]
    write_index_with_default_manifest(
        store, FIXTURE_INDEX_NAME, chunks, build_identical_vectors(3)
    )
    ranked = store.search_by_vector(FIXTURE_INDEX_NAME, [1.0, 0.0], 10)
    assert [item.chunk.chunk_id for item in ranked] == [
        "doc-a#0",
        "doc-b#0",
        "doc-c#0",
    ]
    assert [item.rank for item in ranked] == [1, 2, 3]


def test_search_by_vector_returns_cosine_similarity_as_score(
    store: QdrantIndexStore,
) -> None:
    write_index_with_default_manifest(
        store, FIXTURE_INDEX_NAME, STORE_CHUNKS, STORE_VECTORS
    )
    ranked = store.search_by_vector(FIXTURE_INDEX_NAME, [1.0, 1.0], 10)
    assert [item.score for item in ranked] == pytest.approx([0.7071, 0.7071], abs=1e-3)


def test_search_by_vector_respects_the_limit(store: QdrantIndexStore) -> None:
    write_index_with_default_manifest(
        store, FIXTURE_INDEX_NAME, STORE_CHUNKS, STORE_VECTORS
    )
    ranked = store.search_by_vector(FIXTURE_INDEX_NAME, [0.1, 0.9], 1)
    assert [item.chunk.chunk_id for item in ranked] == ["doc-b#0"]


def test_search_by_vector_returns_the_stored_chunk_unchanged(
    store: QdrantIndexStore,
) -> None:
    chunk = Chunk(
        chunk_id="doc-x#0",
        doc_id="doc-x",
        source="doc-x.md",
        title="제목",
        pages=(2, 3),
        text="본문",
        metadata={"company": "가나전자", "page_count": 2},
    )
    write_index_with_default_manifest(store, FIXTURE_INDEX_NAME, [chunk], [[1.0, 0.0]])
    ranked = store.search_by_vector(FIXTURE_INDEX_NAME, [1.0, 0.0], 5)
    assert [item.chunk for item in ranked] == [chunk]


def test_search_by_vector_with_other_dimension_raises_named_retrieval_error(
    store: QdrantIndexStore, caplog: pytest.LogCaptureFixture
) -> None:
    write_index_with_default_manifest(
        store, FIXTURE_INDEX_NAME, STORE_CHUNKS, STORE_VECTORS
    )
    caplog.set_level(logging.WARNING)
    with pytest.raises(QdrantVectorSearchError) as raised:
        store.search_by_vector(FIXTURE_INDEX_NAME, [1.0, 0.0, 0.0], 5)
    assert isinstance(raised.value, RetrievalError)
    assert "QdrantVectorSearchError" in collect_warning_messages(caplog)[0]


def test_search_on_missing_index_raises_named_error_and_logs_it(
    store: QdrantIndexStore, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    with pytest.raises(QdrantIndexCollectionMissingError) as raised:
        store.search_by_vector("unknown", [1.0, 0.0], 5)
    assert isinstance(raised.value, IndexNotReadyError)
    messages = collect_warning_messages(caplog)
    assert len(messages) == 1
    assert "search_qdrant_by_vector" in messages[0]
    assert "unknown" in messages[0]


def test_search_by_vector_asks_qdrant_once_when_the_query_is_accepted(
    store: QdrantIndexStore,
    client: QdrantClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_index_with_default_manifest(
        store, FIXTURE_INDEX_NAME, STORE_CHUNKS, STORE_VECTORS
    )
    query_spy = spy_on_client_method(monkeypatch, client, "query_points")
    exists_spy = spy_on_client_method(monkeypatch, client, "collection_exists")
    count_spy = spy_on_client_method(monkeypatch, client, "count")
    store.search_by_vector(FIXTURE_INDEX_NAME, [1.0, 0.0], 5)
    assert query_spy.call_count == 1
    assert exists_spy.call_count == 0
    assert count_spy.call_count == 0


def test_search_by_vector_does_not_look_further_when_qdrant_is_unreachable(
    store: QdrantIndexStore,
    client: QdrantClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_index_with_default_manifest(
        store, FIXTURE_INDEX_NAME, STORE_CHUNKS, STORE_VECTORS
    )
    make_client_method_fail(monkeypatch, client, "query_points", build_client_failure())
    exists_spy = spy_on_client_method(monkeypatch, client, "collection_exists")
    count_spy = spy_on_client_method(monkeypatch, client, "count")
    with pytest.raises(QdrantVectorSearchError):
        store.search_by_vector(FIXTURE_INDEX_NAME, [1.0, 0.0], 5)
    assert exists_spy.call_count == 0
    assert count_spy.call_count == 0


def test_search_by_vector_reads_a_server_rejection_of_a_missing_index_as_not_ready(
    store: QdrantIndexStore,
    client: QdrantClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rejection = build_rejected_response(404, "Not Found")
    make_client_method_fail(monkeypatch, client, "query_points", rejection)
    with pytest.raises(QdrantIndexCollectionMissingError):
        store.search_by_vector("unknown", [1.0, 0.0], 5)


def test_search_by_vector_reads_a_server_rejection_on_an_empty_index_as_no_result(
    store: QdrantIndexStore,
    client: QdrantClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_index_with_default_manifest(store, FIXTURE_INDEX_NAME, [], [])
    rejection = build_rejected_response(400, "Bad Request")
    make_client_method_fail(monkeypatch, client, "query_points", rejection)
    assert store.search_by_vector(FIXTURE_INDEX_NAME, [1.0, 0.0], 5) == []


def test_search_by_vector_keeps_the_server_rejection_as_cause_on_a_filled_index(
    store: QdrantIndexStore,
    client: QdrantClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_index_with_default_manifest(
        store, FIXTURE_INDEX_NAME, STORE_CHUNKS, STORE_VECTORS
    )
    rejection = build_rejected_response(400, "Bad Request")
    make_client_method_fail(monkeypatch, client, "query_points", rejection)
    with pytest.raises(QdrantVectorSearchError) as raised:
        store.search_by_vector(FIXTURE_INDEX_NAME, [1.0, 0.0, 0.0], 5)
    assert raised.value.__cause__ is rejection


def create_collection_with_foreign_payload(client: QdrantClient) -> None:
    client.create_collection(
        FIXTURE_INDEX_NAME, VectorParams(size=2, distance=Distance.COSINE)
    )
    client.upsert(
        FIXTURE_INDEX_NAME,
        points=[PointStruct(id=1, vector=[1.0, 0.0], payload={"unexpected": 1})],
    )


def test_search_by_vector_raises_named_error_for_foreign_payload(
    store: QdrantIndexStore, client: QdrantClient, caplog: pytest.LogCaptureFixture
) -> None:
    create_collection_with_foreign_payload(client)
    caplog.set_level(logging.WARNING)
    with pytest.raises(QdrantChunkPayloadError) as raised:
        store.search_by_vector(FIXTURE_INDEX_NAME, [1.0, 0.0], 5)
    assert isinstance(raised.value, RetrievalError)
    assert raised.value.__cause__ is not None
    assert "QdrantChunkPayloadError" in collect_warning_messages(caplog)[0]


def test_search_by_keywords_ranks_by_bm25_score(
    store: QdrantIndexStore,
) -> None:
    chunks = [
        build_chunk("doc-a#0", "주식 소각 결정 주식"),
        build_chunk("doc-b#0", "주식 보고서"),
        build_chunk("doc-c#0", "보고서 매출"),
    ]
    write_index_with_default_manifest(
        store, FIXTURE_INDEX_NAME, chunks, build_identical_vectors(3)
    )
    ranked = store.search_by_keywords(FIXTURE_INDEX_NAME, "주식 소각", 10)
    assert [item.chunk.chunk_id for item in ranked] == ["doc-a#0", "doc-b#0"]
    assert ranked[0].score > ranked[1].score > 0.0


def test_search_by_keywords_scrolls_every_page_of_chunks(
    store: QdrantIndexStore,
    client: QdrantClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = build_numbered_chunks(MULTI_PAGE_CHUNK_COUNT)
    write_index_with_default_manifest(
        store, FIXTURE_INDEX_NAME, chunks, build_identical_vectors(len(chunks))
    )
    scroll_spy = spy_on_client_method(monkeypatch, client, "scroll")
    ranked = store.search_by_keywords(FIXTURE_INDEX_NAME, "공통", len(chunks))
    assert len(ranked) == MULTI_PAGE_CHUNK_COUNT
    assert scroll_spy.call_count == EXPECTED_SCROLL_PAGE_COUNT


def test_search_by_keywords_loads_chunks_once_per_index_name(
    store: QdrantIndexStore,
    client: QdrantClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_index_with_default_manifest(
        store, FIXTURE_INDEX_NAME, STORE_CHUNKS, STORE_VECTORS
    )
    scroll_spy = spy_on_client_method(monkeypatch, client, "scroll")
    store.search_by_keywords(FIXTURE_INDEX_NAME, "주식", 5)
    store.search_by_keywords(FIXTURE_INDEX_NAME, "보고서", 5)
    assert scroll_spy.call_count == 1


def test_search_by_keywords_loads_each_index_name_separately(
    store: QdrantIndexStore,
) -> None:
    write_index_with_default_manifest(
        store, "index-a", STORE_CHUNKS[:1], STORE_VECTORS[:1]
    )
    write_index_with_default_manifest(
        store, "index-b", STORE_CHUNKS[1:], STORE_VECTORS[1:]
    )
    assert [
        item.chunk.chunk_id for item in store.search_by_keywords("index-a", "주식", 5)
    ] == ["doc-a#0"]
    assert store.search_by_keywords("index-b", "주식", 5) == []


def test_write_index_discards_the_cached_keyword_index(
    store: QdrantIndexStore,
) -> None:
    write_index_with_default_manifest(
        store, FIXTURE_INDEX_NAME, STORE_CHUNKS, STORE_VECTORS
    )
    assert store.search_by_keywords(FIXTURE_INDEX_NAME, "주식", 5)
    write_index_with_default_manifest(
        store, FIXTURE_INDEX_NAME, STORE_CHUNKS[1:], STORE_VECTORS[1:]
    )
    assert store.search_by_keywords(FIXTURE_INDEX_NAME, "주식", 5) == []
    assert [
        item.chunk.chunk_id
        for item in store.search_by_keywords(FIXTURE_INDEX_NAME, "보고서", 5)
    ] == ["doc-b#0"]


def test_search_by_keywords_raises_named_error_for_foreign_payload(
    store: QdrantIndexStore, client: QdrantClient
) -> None:
    create_collection_with_foreign_payload(client)
    with pytest.raises(QdrantChunkPayloadError):
        store.search_by_keywords(FIXTURE_INDEX_NAME, "주식", 5)


@pytest.mark.parametrize(
    "index_name", ["", "../escape", "has space", "-leading", "default__manifest"]
)
def test_every_operation_rejects_unusable_index_names(
    store: QdrantIndexStore, index_name: str
) -> None:
    with pytest.raises(InvalidInputError):
        write_index_with_default_manifest(
            store, index_name, STORE_CHUNKS, STORE_VECTORS
        )
    with pytest.raises(InvalidInputError):
        store.search_by_vector(index_name, [1.0, 0.0], 5)
    with pytest.raises(InvalidInputError):
        store.search_by_keywords(index_name, "주식", 5)
    with pytest.raises(InvalidInputError):
        store.read_manifest(index_name)
