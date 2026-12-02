from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, UpdateResult

from kant4.rag.indexing import (
    IndexStore,
    InMemoryIndexStore,
    JsonFileIndexStore,
)
from kant4.rag.indexing import json_store as json_store_module
from kant4.rag.indexing import memory_store as memory_store_module
from kant4.shared_model.errors import ContractError, IngestError
from tests.rag.builders import (
    FIXTURE_INDEX_NAME,
    STORE_CHUNKS,
    STORE_VECTORS,
    build_named_index_manifest,
)
from tests.rag.indexing.qdrant_builders import (
    build_memory_qdrant_client,
    build_memory_qdrant_store,
    collect_collection_names,
)

OLD_MANIFEST = build_named_index_manifest()
NEW_MANIFEST = OLD_MANIFEST.model_copy(update={"fingerprint": "new-fingerprint"})
NEW_CHUNKS = STORE_CHUNKS[:1]
NEW_VECTORS = STORE_VECTORS[:1]
WRITE_STAGES = ["chunk", "manifest", "activation"]
INJECTED_MESSAGE = "injected failure"
MANIFEST_COLLECTION_SUFFIX = "__manifest"


def raise_injected_failure(*arguments: object, **keyword_arguments: object) -> NoReturn:
    raise IngestError(INJECTED_MESSAGE)


def raise_injected_os_error(
    *arguments: object, **keyword_arguments: object
) -> NoReturn:
    raise OSError(INJECTED_MESSAGE)


class FailingRecordMap(dict[str, object]):
    def __setitem__(self, key: str, value: object) -> None:
        raise_injected_failure()


@dataclass
class StoreUnderTest:
    store: IndexStore
    inject_failure: Callable[[pytest.MonkeyPatch, str], None]
    list_leftovers: Callable[[], set[str]]


def build_memory_store_under_test() -> StoreUnderTest:
    store = InMemoryIndexStore()

    def inject_failure(monkeypatch: pytest.MonkeyPatch, stage: str) -> None:
        if stage == "chunk":
            monkeypatch.setattr(
                memory_store_module, "IndexContents", raise_injected_failure
            )
        if stage == "manifest":
            monkeypatch.setattr(
                memory_store_module,
                "check_manifest_matches_index_name",
                raise_injected_failure,
            )
        if stage == "activation":
            monkeypatch.setattr(store, "_records_by_name", FailingRecordMap())

    return StoreUnderTest(store, inject_failure, lambda: set())


def build_json_store_under_test(directory: Path) -> StoreUnderTest:
    store = JsonFileIndexStore(directory)

    def inject_failure(monkeypatch: pytest.MonkeyPatch, stage: str) -> None:
        if stage == "chunk":
            monkeypatch.setattr(
                json_store_module, "IndexContents", raise_injected_failure
            )
        if stage == "manifest":
            monkeypatch.setattr(
                json_store_module.StoredIndex, "model_dump_json", raise_injected_failure
            )
        if stage == "activation":
            monkeypatch.setattr(
                "kant4.rag.indexing.json_store.os.replace", raise_injected_os_error
            )

    def list_leftovers() -> set[str]:
        if not directory.exists():
            return set()
        return {path.name for path in directory.iterdir()} - {
            f"{FIXTURE_INDEX_NAME}.json"
        }

    return StoreUnderTest(store, inject_failure, list_leftovers)


def inject_qdrant_manifest_failure(
    client: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_upsert = client.upsert

    def upsert_except_manifest(
        collection_name: str,
        points: Sequence[PointStruct],
        timeout: int | None = None,
    ) -> UpdateResult:
        if collection_name.endswith(MANIFEST_COLLECTION_SUFFIX):
            raise_injected_failure()
        return original_upsert(collection_name, points=points, timeout=timeout)

    monkeypatch.setattr(client, "upsert", upsert_except_manifest)


def build_qdrant_store_under_test() -> StoreUnderTest:
    client = build_memory_qdrant_client()
    store = build_memory_qdrant_store(client)

    def inject_failure(monkeypatch: pytest.MonkeyPatch, stage: str) -> None:
        if stage == "chunk":
            monkeypatch.setattr(client, "upsert", raise_injected_failure)
        if stage == "manifest":
            inject_qdrant_manifest_failure(client, monkeypatch)
        if stage == "activation":
            monkeypatch.setattr(
                client, "update_collection_aliases", raise_injected_failure
            )

    return StoreUnderTest(
        store, inject_failure, lambda: collect_collection_names(client)
    )


@pytest.fixture(params=["memory", "json", "qdrant"])
def store_under_test(request: pytest.FixtureRequest, tmp_path: Path) -> StoreUnderTest:
    if request.param == "memory":
        return build_memory_store_under_test()
    if request.param == "json":
        return build_json_store_under_test(tmp_path / "index")
    return build_qdrant_store_under_test()


def assert_old_index_is_intact(store: IndexStore) -> None:
    assert store.read_manifest(FIXTURE_INDEX_NAME) == OLD_MANIFEST
    by_vector = store.search_by_vector(FIXTURE_INDEX_NAME, [0.1, 0.9], 10)
    assert [item.chunk.chunk_id for item in by_vector] == ["doc-b#0", "doc-a#0"]
    by_keywords = store.search_by_keywords(FIXTURE_INDEX_NAME, "소각 결정", 10)
    assert [item.chunk.chunk_id for item in by_keywords] == ["doc-a#0"]


@pytest.mark.parametrize("stage", WRITE_STAGES)
def test_write_index_failure_keeps_the_previous_index_and_manifest(
    store_under_test: StoreUnderTest, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    store = store_under_test.store
    store.write_index(FIXTURE_INDEX_NAME, STORE_CHUNKS, STORE_VECTORS, OLD_MANIFEST)
    leftovers_before = store_under_test.list_leftovers()
    store_under_test.inject_failure(monkeypatch, stage)
    with pytest.raises(ContractError):
        store.write_index(FIXTURE_INDEX_NAME, NEW_CHUNKS, NEW_VECTORS, NEW_MANIFEST)
    monkeypatch.undo()
    assert_old_index_is_intact(store)
    assert store_under_test.list_leftovers() == leftovers_before


@pytest.mark.parametrize("stage", WRITE_STAGES)
def test_write_index_failure_without_previous_index_leaves_nothing_active(
    store_under_test: StoreUnderTest, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    store = store_under_test.store
    store_under_test.inject_failure(monkeypatch, stage)
    with pytest.raises(ContractError):
        store.write_index(FIXTURE_INDEX_NAME, NEW_CHUNKS, NEW_VECTORS, NEW_MANIFEST)
    monkeypatch.undo()
    assert store.read_manifest(FIXTURE_INDEX_NAME) is None
    assert store_under_test.list_leftovers() == set()
