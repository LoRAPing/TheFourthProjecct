import logging
from unittest.mock import DEFAULT, MagicMock

import pytest
from qdrant_client import QdrantClient

from kant4.rag.indexing import (
    QdrantChunkWriteError,
    QdrantClientCloseError,
    QdrantIndexAliasSwitchError,
    QdrantIndexDeleteError,
    QdrantIndexStore,
    QdrantManifestWriteError,
    close_qdrant_index_stores,
    create_qdrant_index_store,
    qdrant_factory,
    qdrant_store,
)
from kant4.rag.indexing.qdrant_payload import UPSERT_BATCH_SIZE, check_index_name
from kant4.shared_model.errors import InvalidInputError
from kant4.shared_model.types import IndexManifest
from tests.rag.builders import (
    FIXTURE_INDEX_NAME,
    STORE_CHUNKS,
    STORE_VECTORS,
    build_named_index_manifest,
    write_index_with_default_manifest,
)
from tests.rag.indexing.qdrant_builders import (
    build_client_failure,
    build_identical_vectors,
    build_memory_qdrant_client,
    build_memory_qdrant_store,
    build_numbered_chunks,
    collect_aliases,
    collect_collection_names,
    create_legacy_collection,
    create_legacy_manifest_collection,
    find_physical_name,
    make_client_method_fail,
    make_client_method_fail_after_healthy_calls,
)
from tests.shared_model.factories import build_index_manifest

OLD_CHUNK_IDS = ["doc-a#0", "doc-b#0"]
OLD_FINGERPRINT = "old-fingerprint"
NEW_CHUNK_COUNT = 3
SECOND_CALL = 2
FIRST_CALL = 1
LATER_CALL_ALLOWANCE = 50
LEFTOVER_BUILD_NAME = f"{FIXTURE_INDEX_NAME}__build_0123456789ab"
NEIGHBOR_INDEX_NAME = f"{FIXTURE_INDEX_NAME}2"
ANY_QUERY_VECTOR = [0.0, 1.0]
SEARCH_LIMIT = 100
STORE_URL = "http://qdrant.invalid:6333"
STORE_TIMEOUT_SECONDS = 1.0


@pytest.fixture
def client() -> QdrantClient:
    return build_memory_qdrant_client()


@pytest.fixture
def store(client: QdrantClient) -> QdrantIndexStore:
    return build_memory_qdrant_store(client)


def fix_vector_size(chunks: object, vectors: object) -> int:
    return len(STORE_VECTORS[0])


def build_old_manifest() -> IndexManifest:
    return build_index_manifest().model_copy(
        update={"index_name": FIXTURE_INDEX_NAME, "fingerprint": OLD_FINGERPRINT}
    )


def write_old_index(store: QdrantIndexStore) -> None:
    store.write_index(
        FIXTURE_INDEX_NAME, STORE_CHUNKS, STORE_VECTORS, build_old_manifest()
    )


def rewrite_with_new_chunks(store: QdrantIndexStore) -> None:
    chunks = build_numbered_chunks(NEW_CHUNK_COUNT)
    write_index_with_default_manifest(
        store, FIXTURE_INDEX_NAME, chunks, build_identical_vectors(NEW_CHUNK_COUNT)
    )


def read_searchable_chunk_ids(store: QdrantIndexStore) -> list[str]:
    ranked = store.search_by_vector(FIXTURE_INDEX_NAME, ANY_QUERY_VECTOR, SEARCH_LIMIT)
    return sorted(item.chunk.chunk_id for item in ranked)


def assert_old_index_is_intact(store: QdrantIndexStore, client: QdrantClient) -> None:
    assert read_searchable_chunk_ids(store) == OLD_CHUNK_IDS
    manifest = store.read_manifest(FIXTURE_INDEX_NAME)
    assert manifest is not None
    assert manifest.fingerprint == OLD_FINGERPRINT
    assert len(collect_collection_names(client)) == len(("chunks", "manifest"))


def collect_warning_messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
    ]


def make_nth_call_fail(
    monkeypatch: pytest.MonkeyPatch,
    client: QdrantClient,
    method_name: str,
    failing_call_number: int,
    failure: Exception,
) -> None:
    call_plan = [DEFAULT] * (failing_call_number - 1) + [failure]
    call_plan.extend([DEFAULT] * LATER_CALL_ALLOWANCE)
    spy = MagicMock(wraps=getattr(client, method_name), side_effect=call_plan)
    monkeypatch.setattr(client, method_name, spy)


def test_a_failed_batch_leaves_the_previous_index_searchable(
    store: QdrantIndexStore, client: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_old_index(store)
    make_nth_call_fail(
        monkeypatch, client, "upsert", SECOND_CALL, build_client_failure()
    )
    chunk_count = UPSERT_BATCH_SIZE + 5
    with pytest.raises(QdrantChunkWriteError):
        write_index_with_default_manifest(
            store,
            FIXTURE_INDEX_NAME,
            build_numbered_chunks(chunk_count),
            build_identical_vectors(chunk_count),
        )
    assert_old_index_is_intact(store, client)


def test_a_vector_the_server_rejects_leaves_the_previous_index_searchable(
    store: QdrantIndexStore, client: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_old_index(store)
    monkeypatch.setattr(qdrant_store, "find_collection_vector_size", fix_vector_size)
    chunks = build_numbered_chunks(NEW_CHUNK_COUNT)
    with pytest.raises(QdrantChunkWriteError):
        write_index_with_default_manifest(
            store, FIXTURE_INDEX_NAME, chunks, [[1.0, 0.0, 0.0]] * 3
        )
    assert_old_index_is_intact(store, client)


def test_a_failed_collection_creation_leaves_the_previous_index_searchable(
    store: QdrantIndexStore, client: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_old_index(store)
    make_client_method_fail(
        monkeypatch, client, "create_collection", build_client_failure()
    )
    with pytest.raises(QdrantChunkWriteError):
        rewrite_with_new_chunks(store)
    assert_old_index_is_intact(store, client)


def test_a_failed_alias_switch_leaves_the_previous_index_searchable(
    store: QdrantIndexStore, client: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_old_index(store)
    make_client_method_fail(
        monkeypatch, client, "update_collection_aliases", build_client_failure()
    )
    with pytest.raises(QdrantIndexAliasSwitchError):
        rewrite_with_new_chunks(store)
    assert_old_index_is_intact(store, client)


def test_a_failed_alias_lookup_leaves_the_previous_index_searchable(
    store: QdrantIndexStore, client: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_old_index(store)
    make_nth_call_fail(
        monkeypatch, client, "get_aliases", FIRST_CALL, build_client_failure()
    )
    with pytest.raises(QdrantIndexAliasSwitchError):
        rewrite_with_new_chunks(store)
    assert_old_index_is_intact(store, client)


def test_a_failed_manifest_upsert_leaves_the_previous_index_and_manifest(
    store: QdrantIndexStore, client: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_old_index(store)
    make_client_method_fail_after_healthy_calls(
        monkeypatch, client, "upsert", build_client_failure(), FIRST_CALL
    )
    with pytest.raises(QdrantManifestWriteError):
        rewrite_with_new_chunks(store)
    assert_old_index_is_intact(store, client)


def test_a_failed_manifest_collection_creation_leaves_the_previous_index_and_manifest(
    store: QdrantIndexStore, client: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_old_index(store)
    make_client_method_fail_after_healthy_calls(
        monkeypatch, client, "create_collection", build_client_failure(), FIRST_CALL
    )
    with pytest.raises(QdrantManifestWriteError):
        rewrite_with_new_chunks(store)
    assert_old_index_is_intact(store, client)


def test_a_failed_manifest_upsert_keeps_the_legacy_collection_and_its_manifest(
    store: QdrantIndexStore, client: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    create_legacy_collection(client, FIXTURE_INDEX_NAME, STORE_CHUNKS, STORE_VECTORS)
    create_legacy_manifest_collection(client, FIXTURE_INDEX_NAME, build_old_manifest())
    make_client_method_fail_after_healthy_calls(
        monkeypatch, client, "upsert", build_client_failure(), FIRST_CALL
    )
    with pytest.raises(QdrantManifestWriteError):
        rewrite_with_new_chunks(store)
    assert collect_collection_names(client) == {
        FIXTURE_INDEX_NAME,
        f"{FIXTURE_INDEX_NAME}__manifest",
    }
    assert read_searchable_chunk_ids(store) == OLD_CHUNK_IDS
    assert store.read_manifest(FIXTURE_INDEX_NAME) == build_old_manifest()


def test_a_failed_build_that_cannot_be_cleaned_up_warns_and_raises_the_write_error(
    store: QdrantIndexStore,
    client: QdrantClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    write_old_index(store)
    make_client_method_fail(
        monkeypatch, client, "update_collection_aliases", build_client_failure()
    )
    make_client_method_fail(
        monkeypatch, client, "delete_collection", build_client_failure()
    )
    caplog.set_level(logging.WARNING)
    with pytest.raises(QdrantIndexAliasSwitchError):
        rewrite_with_new_chunks(store)
    messages = collect_warning_messages(caplog)
    assert any("error=QdrantIndexAliasSwitchError" in message for message in messages)
    assert any(
        "error=QdrantCollectionCleanupError" in message
        and "action=discard_qdrant_build_collection" in message
        for message in messages
    )
    assert read_searchable_chunk_ids(store) == OLD_CHUNK_IDS


def test_a_replaced_collection_that_cannot_be_deleted_only_warns(
    store: QdrantIndexStore,
    client: QdrantClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    write_old_index(store)
    make_client_method_fail(
        monkeypatch, client, "delete_collection", build_client_failure()
    )
    caplog.set_level(logging.WARNING)
    rewrite_with_new_chunks(store)
    messages = collect_warning_messages(caplog)
    assert any(
        "error=QdrantCollectionCleanupError" in message
        and "action=discard_qdrant_replaced_collection" in message
        for message in messages
    )
    assert len(read_searchable_chunk_ids(store)) == NEW_CHUNK_COUNT
    assert store.read_manifest(FIXTURE_INDEX_NAME) == build_named_index_manifest()


def test_a_successful_rebuild_switches_the_alias_and_removes_the_old_collection(
    store: QdrantIndexStore, client: QdrantClient
) -> None:
    write_old_index(store)
    old_physical_name = find_physical_name(client, FIXTURE_INDEX_NAME)
    rewrite_with_new_chunks(store)
    new_physical_name = find_physical_name(client, FIXTURE_INDEX_NAME)
    assert new_physical_name != old_physical_name
    assert collect_collection_names(client) == {
        new_physical_name,
        f"{new_physical_name}__manifest",
    }
    assert len(read_searchable_chunk_ids(store)) == NEW_CHUNK_COUNT


def test_a_successful_rebuild_removes_leftover_builds_of_the_same_index_only(
    store: QdrantIndexStore, client: QdrantClient
) -> None:
    write_old_index(store)
    create_legacy_collection(client, LEFTOVER_BUILD_NAME, STORE_CHUNKS, STORE_VECTORS)
    neighbor_build_name = f"{NEIGHBOR_INDEX_NAME}__build_0123456789ab"
    create_legacy_collection(client, neighbor_build_name, STORE_CHUNKS, STORE_VECTORS)
    rewrite_with_new_chunks(store)
    assert LEFTOVER_BUILD_NAME not in collect_collection_names(client)
    assert neighbor_build_name in collect_collection_names(client)


def test_a_legacy_physical_collection_is_migrated_to_an_alias(
    store: QdrantIndexStore, client: QdrantClient
) -> None:
    create_legacy_collection(client, FIXTURE_INDEX_NAME, STORE_CHUNKS, STORE_VECTORS)
    create_legacy_manifest_collection(client, FIXTURE_INDEX_NAME, build_old_manifest())
    rewrite_with_new_chunks(store)
    physical_name = find_physical_name(client, FIXTURE_INDEX_NAME)
    assert collect_collection_names(client) == {
        physical_name,
        f"{physical_name}__manifest",
    }
    assert len(read_searchable_chunk_ids(store)) == NEW_CHUNK_COUNT
    assert store.read_manifest(FIXTURE_INDEX_NAME) == build_named_index_manifest()


def test_a_legacy_collection_serves_searches_and_manifest_before_the_first_rebuild(
    store: QdrantIndexStore, client: QdrantClient
) -> None:
    create_legacy_collection(client, FIXTURE_INDEX_NAME, STORE_CHUNKS, STORE_VECTORS)
    manifest = build_old_manifest()
    create_legacy_manifest_collection(client, FIXTURE_INDEX_NAME, manifest)
    assert read_searchable_chunk_ids(store) == OLD_CHUNK_IDS
    assert collect_aliases(client) == {}
    assert store.read_manifest(FIXTURE_INDEX_NAME) == manifest


def test_a_failed_build_keeps_the_legacy_collection(
    store: QdrantIndexStore, client: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    create_legacy_collection(client, FIXTURE_INDEX_NAME, STORE_CHUNKS, STORE_VECTORS)
    make_client_method_fail(monkeypatch, client, "upsert", build_client_failure())
    with pytest.raises(QdrantChunkWriteError):
        rewrite_with_new_chunks(store)
    assert collect_collection_names(client) == {FIXTURE_INDEX_NAME}
    assert read_searchable_chunk_ids(store) == OLD_CHUNK_IDS


def test_a_failed_legacy_deletion_keeps_the_legacy_collection_and_drops_the_build(
    store: QdrantIndexStore, client: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    create_legacy_collection(client, FIXTURE_INDEX_NAME, STORE_CHUNKS, STORE_VECTORS)
    real_delete_collection = client.delete_collection
    failure = build_client_failure()

    def fail_on_legacy_only(collection_name: str, **kwargs: float) -> bool:
        if collection_name == FIXTURE_INDEX_NAME:
            raise failure
        return real_delete_collection(collection_name)

    monkeypatch.setattr(client, "delete_collection", fail_on_legacy_only)
    with pytest.raises(QdrantIndexDeleteError) as raised:
        rewrite_with_new_chunks(store)
    assert raised.value.__cause__ is failure
    assert collect_collection_names(client) == {FIXTURE_INDEX_NAME}
    assert read_searchable_chunk_ids(store) == OLD_CHUNK_IDS


def test_a_failed_alias_creation_after_legacy_deletion_keeps_the_built_data(
    store: QdrantIndexStore,
    client: QdrantClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    create_legacy_collection(client, FIXTURE_INDEX_NAME, STORE_CHUNKS, STORE_VECTORS)
    make_client_method_fail(
        monkeypatch, client, "update_collection_aliases", build_client_failure()
    )
    caplog.set_level(logging.WARNING)
    with pytest.raises(QdrantIndexAliasSwitchError):
        rewrite_with_new_chunks(store)
    [kept_name] = [
        name
        for name in collect_collection_names(client)
        if not name.endswith("__manifest")
    ]
    assert kept_name.startswith(f"{FIXTURE_INDEX_NAME}__build_")
    assert client.count(kept_name).count == NEW_CHUNK_COUNT
    assert any(kept_name in message for message in collect_warning_messages(caplog))


@pytest.mark.parametrize(
    "index_name", ["name__build_0123456789ab", "a__build_ffffffffffff"]
)
def test_check_index_name_rejects_names_shaped_like_build_collections(
    index_name: str,
) -> None:
    with pytest.raises(InvalidInputError):
        check_index_name(index_name)


@pytest.mark.parametrize("index_name", ["name__build_0123456789abc", "name__build_x"])
def test_check_index_name_accepts_names_that_only_resemble_the_build_shape(
    index_name: str,
) -> None:
    check_index_name(index_name)


def test_close_closes_the_client(
    store: QdrantIndexStore, client: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed: list[bool] = []
    monkeypatch.setattr(client, "close", lambda: closed.append(True))
    store.close()
    assert closed == [True]


def test_close_failure_becomes_the_named_error_and_is_logged(
    store: QdrantIndexStore,
    client: QdrantClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    failure = build_client_failure()
    make_client_method_fail(monkeypatch, client, "close", failure)
    caplog.set_level(logging.WARNING)
    with pytest.raises(QdrantClientCloseError) as raised:
        store.close()
    assert raised.value.__cause__ is failure
    [message] = collect_warning_messages(caplog)
    assert "action=close_qdrant_client" in message
    assert "error=QdrantClientCloseError" in message


class RecordingStore:
    def __init__(self, url: str, timeout_seconds: int) -> None:
        self.closed_count = 0

    def close(self) -> None:
        self.closed_count += 1


class FailingStore(RecordingStore):
    def close(self) -> None:
        self.closed_count += 1
        raise QdrantClientCloseError("closing failed")


def create_two_stores_with_factory(
    monkeypatch: pytest.MonkeyPatch, store_types: list[type[RecordingStore]]
) -> list[RecordingStore]:
    created: list[RecordingStore] = []

    def build_next_store(url: str, timeout_seconds: int) -> RecordingStore:
        created_store = store_types[len(created)](url, timeout_seconds)
        created.append(created_store)
        return created_store

    monkeypatch.setattr(qdrant_factory, "QdrantIndexStore", build_next_store)
    for _ in store_types:
        create_qdrant_index_store(STORE_URL, STORE_TIMEOUT_SECONDS)
    return created


def test_close_qdrant_index_stores_closes_every_created_store_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = create_two_stores_with_factory(
        monkeypatch, [RecordingStore, RecordingStore]
    )
    close_qdrant_index_stores()
    close_qdrant_index_stores()
    assert [store.closed_count for store in created] == [1, 1]


def test_close_qdrant_index_stores_closes_the_rest_when_one_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = create_two_stores_with_factory(
        monkeypatch, [FailingStore, RecordingStore]
    )
    with pytest.raises(QdrantClientCloseError):
        close_qdrant_index_stores()
    assert [store.closed_count for store in created] == [1, 1]
