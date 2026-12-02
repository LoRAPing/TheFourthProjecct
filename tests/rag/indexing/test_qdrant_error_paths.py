import logging
from collections.abc import Callable
from dataclasses import dataclass

import pytest
from qdrant_client import QdrantClient

from kant4.rag.indexing import (
    QdrantChunkWriteError,
    QdrantIndexAliasSwitchError,
    QdrantIndexStore,
    QdrantKeywordIndexLoadError,
    QdrantManifestReadError,
    QdrantManifestWriteError,
    QdrantVectorSearchError,
)
from kant4.shared_model.errors import (
    ContractError,
    IndexNotReadyError,
    IngestError,
    RetrievalError,
)
from tests.rag.builders import (
    FIXTURE_INDEX_NAME,
    STORE_CHUNKS,
    STORE_VECTORS,
    write_index_with_default_manifest,
)
from tests.rag.indexing.qdrant_builders import (
    LEAKED_CREDENTIAL,
    build_client_failure,
    build_memory_qdrant_client,
    build_memory_qdrant_store,
    make_client_method_fail_after_healthy_calls,
)

StoreOperation = Callable[[QdrantIndexStore], None]


@dataclass(frozen=True)
class ErrorPathCase:
    label: str
    failing_method: str
    operation: StoreOperation
    prepare_index: StoreOperation
    error_type: type[ContractError]
    contract_type: type[ContractError]
    action: str
    healthy_call_count: int = 0


def prepare_nothing(store: QdrantIndexStore) -> None:
    return None


def prepare_index_with_manifest(store: QdrantIndexStore) -> None:
    write_index_with_default_manifest(
        store, FIXTURE_INDEX_NAME, STORE_CHUNKS, STORE_VECTORS
    )


def write_index_operation(store: QdrantIndexStore) -> None:
    write_index_with_default_manifest(
        store, FIXTURE_INDEX_NAME, STORE_CHUNKS, STORE_VECTORS
    )


def read_manifest_operation(store: QdrantIndexStore) -> None:
    store.read_manifest(FIXTURE_INDEX_NAME)


def search_by_vector_operation(store: QdrantIndexStore) -> None:
    store.search_by_vector(FIXTURE_INDEX_NAME, [1.0, 0.0], 5)


def search_by_vector_with_other_dimension_operation(store: QdrantIndexStore) -> None:
    store.search_by_vector(FIXTURE_INDEX_NAME, [1.0, 0.0, 0.0], 5)


def search_by_keywords_operation(store: QdrantIndexStore) -> None:
    store.search_by_keywords(FIXTURE_INDEX_NAME, "주식", 5)


ERROR_PATH_CASES = [
    ErrorPathCase(
        "publish_alias_lookup",
        "get_aliases",
        write_index_operation,
        prepare_nothing,
        QdrantIndexAliasSwitchError,
        IngestError,
        "switch_qdrant_index_alias",
    ),
    ErrorPathCase(
        "publish_alias_switch",
        "update_collection_aliases",
        write_index_operation,
        prepare_index_with_manifest,
        QdrantIndexAliasSwitchError,
        IngestError,
        "switch_qdrant_index_alias",
    ),
    ErrorPathCase(
        "chunk_collection_creation",
        "create_collection",
        write_index_operation,
        prepare_nothing,
        QdrantChunkWriteError,
        IngestError,
        "write_qdrant_chunks",
    ),
    ErrorPathCase(
        "chunk_upsert",
        "upsert",
        write_index_operation,
        prepare_nothing,
        QdrantChunkWriteError,
        IngestError,
        "write_qdrant_chunks",
    ),
    ErrorPathCase(
        "manifest_upsert",
        "upsert",
        write_index_operation,
        prepare_nothing,
        QdrantManifestWriteError,
        IngestError,
        "write_qdrant_manifest",
        healthy_call_count=1,
    ),
    ErrorPathCase(
        "manifest_collection_creation",
        "create_collection",
        write_index_operation,
        prepare_nothing,
        QdrantManifestWriteError,
        IngestError,
        "write_qdrant_manifest",
        healthy_call_count=1,
    ),
    ErrorPathCase(
        "manifest_existence_read",
        "collection_exists",
        read_manifest_operation,
        prepare_index_with_manifest,
        QdrantManifestReadError,
        IndexNotReadyError,
        "read_qdrant_manifest",
    ),
    ErrorPathCase(
        "manifest_retrieve",
        "retrieve",
        read_manifest_operation,
        prepare_index_with_manifest,
        QdrantManifestReadError,
        IndexNotReadyError,
        "read_qdrant_manifest",
    ),
    ErrorPathCase(
        "vector_alias_lookup_after_rejected_query",
        "get_aliases",
        search_by_vector_operation,
        prepare_nothing,
        QdrantVectorSearchError,
        RetrievalError,
        "search_qdrant_by_vector",
    ),
    ErrorPathCase(
        "vector_point_count_after_rejected_query",
        "count",
        search_by_vector_with_other_dimension_operation,
        prepare_index_with_manifest,
        QdrantVectorSearchError,
        RetrievalError,
        "search_qdrant_by_vector",
    ),
    ErrorPathCase(
        "vector_query",
        "query_points",
        search_by_vector_operation,
        prepare_index_with_manifest,
        QdrantVectorSearchError,
        RetrievalError,
        "search_qdrant_by_vector",
    ),
    ErrorPathCase(
        "keyword_alias_lookup",
        "get_aliases",
        search_by_keywords_operation,
        prepare_index_with_manifest,
        QdrantKeywordIndexLoadError,
        RetrievalError,
        "load_qdrant_keyword_index",
    ),
    ErrorPathCase(
        "keyword_scroll",
        "scroll",
        search_by_keywords_operation,
        prepare_index_with_manifest,
        QdrantKeywordIndexLoadError,
        RetrievalError,
        "load_qdrant_keyword_index",
    ),
]


def prepare_store(case: ErrorPathCase) -> tuple[QdrantIndexStore, QdrantClient]:
    client = build_memory_qdrant_client()
    store = build_memory_qdrant_store(client)
    case.prepare_index(store)
    return store, client


@pytest.mark.parametrize("case", ERROR_PATH_CASES, ids=lambda case: case.label)
def test_client_failure_becomes_the_named_error_with_the_cause_attached(
    case: ErrorPathCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, client = prepare_store(case)
    failure = build_client_failure()
    make_client_method_fail_after_healthy_calls(
        monkeypatch, client, case.failing_method, failure, case.healthy_call_count
    )
    with pytest.raises(case.error_type) as raised:
        case.operation(store)
    assert type(raised.value) is case.error_type
    assert isinstance(raised.value, case.contract_type)
    assert raised.value.__cause__ is failure


@pytest.mark.parametrize("case", ERROR_PATH_CASES, ids=lambda case: case.label)
def test_client_failure_logs_action_error_name_and_index_name(
    case: ErrorPathCase,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    store, client = prepare_store(case)
    make_client_method_fail_after_healthy_calls(
        monkeypatch,
        client,
        case.failing_method,
        build_client_failure(),
        case.healthy_call_count,
    )
    caplog.set_level(logging.WARNING)
    with pytest.raises(case.error_type):
        case.operation(store)
    warning_messages = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
    ]
    assert len(warning_messages) == 1
    assert f"action={case.action}" in warning_messages[0]
    assert f"error={case.error_type.__name__}" in warning_messages[0]
    assert f"index={FIXTURE_INDEX_NAME}" in warning_messages[0]


@pytest.mark.parametrize("case", ERROR_PATH_CASES, ids=lambda case: case.label)
def test_client_failure_keeps_credentials_out_of_logs_and_error_message(
    case: ErrorPathCase,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    store, client = prepare_store(case)
    make_client_method_fail_after_healthy_calls(
        monkeypatch,
        client,
        case.failing_method,
        build_client_failure(),
        case.healthy_call_count,
    )
    caplog.set_level(logging.DEBUG)
    with pytest.raises(case.error_type) as raised:
        case.operation(store)
    assert LEAKED_CREDENTIAL not in caplog.text
    assert LEAKED_CREDENTIAL not in str(raised.value)
    assert "ConnectionError" in caplog.text
