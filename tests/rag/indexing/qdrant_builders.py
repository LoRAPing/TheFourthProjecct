from unittest.mock import MagicMock

import pytest
from httpx import Headers
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import Distance, PointStruct, VectorParams

from kant4.rag.indexing import QdrantIndexStore
from kant4.rag.indexing.qdrant_payload import (
    MANIFEST_VECTOR_SIZE,
    build_manifest_collection_name,
    build_manifest_point,
    build_point_id,
)
from kant4.shared_model.types import Chunk, IndexManifest
from tests.rag.builders import build_chunk

QDRANT_TEST_TIMEOUT_SECONDS = 3
LEAKED_CREDENTIAL = "hunter2-credential"
CREDENTIAL_URL = f"http://kant:{LEAKED_CREDENTIAL}@qdrant:6333"
CLIENT_FAILURE_MESSAGE = f"cannot reach {CREDENTIAL_URL}"


def build_memory_qdrant_client() -> QdrantClient:
    return QdrantClient(":memory:")


def build_memory_qdrant_store(client: QdrantClient | None = None) -> QdrantIndexStore:
    return QdrantIndexStore(
        build_memory_qdrant_client() if client is None else client,
        QDRANT_TEST_TIMEOUT_SECONDS,
    )


def build_numbered_chunks(count: int, text_prefix: str = "공통 단어") -> list[Chunk]:
    return [
        build_chunk(f"doc-{number:04d}#0", f"{text_prefix} {number}")
        for number in range(count)
    ]


def build_identical_vectors(count: int) -> list[list[float]]:
    return [[1.0, 0.0] for _ in range(count)]


def build_client_failure() -> ConnectionError:
    return ConnectionError(CLIENT_FAILURE_MESSAGE)


def build_rejected_response(status_code: int, reason_phrase: str) -> UnexpectedResponse:
    return UnexpectedResponse(status_code, reason_phrase, b"{}", Headers())


def make_client_method_fail(
    monkeypatch: pytest.MonkeyPatch,
    client: QdrantClient,
    method_name: str,
    failure: Exception,
) -> None:
    failing_method = MagicMock(side_effect=failure)
    monkeypatch.setattr(client, method_name, failing_method)


def make_client_method_fail_after_healthy_calls(
    monkeypatch: pytest.MonkeyPatch,
    client: QdrantClient,
    method_name: str,
    failure: Exception,
    healthy_call_count: int,
) -> None:
    original_method = getattr(client, method_name)
    calls_made: list[None] = []

    def fail_after_healthy_calls(
        *arguments: object, **keyword_arguments: object
    ) -> object:
        if len(calls_made) >= healthy_call_count:
            raise failure
        calls_made.append(None)
        return original_method(*arguments, **keyword_arguments)

    monkeypatch.setattr(client, method_name, fail_after_healthy_calls)


def spy_on_client_method(
    monkeypatch: pytest.MonkeyPatch, client: QdrantClient, method_name: str
) -> MagicMock:
    spy = MagicMock(wraps=getattr(client, method_name))
    monkeypatch.setattr(client, method_name, spy)
    return spy


def collect_collection_names(client: QdrantClient) -> set[str]:
    return {collection.name for collection in client.get_collections().collections}


def collect_aliases(client: QdrantClient) -> dict[str, str]:
    return {
        alias.alias_name: alias.collection_name
        for alias in client.get_aliases().aliases
    }


def find_physical_name(client: QdrantClient, index_name: str) -> str:
    return collect_aliases(client)[index_name]


def create_legacy_collection(
    client: QdrantClient,
    index_name: str,
    chunks: list[Chunk],
    vectors: list[list[float]],
) -> None:
    client.create_collection(
        index_name,
        vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
    )
    client.upsert(
        index_name,
        points=[
            PointStruct(
                id=build_point_id(chunk.chunk_id),
                vector=vector,
                payload=chunk.model_dump(mode="json"),
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ],
    )


def create_legacy_manifest_collection(
    client: QdrantClient, index_name: str, manifest: IndexManifest
) -> None:
    manifest_collection_name = build_manifest_collection_name(index_name)
    client.create_collection(
        manifest_collection_name,
        vectors_config=VectorParams(
            size=MANIFEST_VECTOR_SIZE, distance=Distance.EUCLID
        ),
    )
    client.upsert(manifest_collection_name, points=[build_manifest_point(manifest)])
