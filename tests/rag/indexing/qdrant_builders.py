from unittest.mock import MagicMock

import pytest
from httpx import Headers
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse

from kant4.rag.indexing import QdrantIndexStore
from kant4.shared_model.types import Chunk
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


def spy_on_client_method(
    monkeypatch: pytest.MonkeyPatch, client: QdrantClient, method_name: str
) -> MagicMock:
    spy = MagicMock(wraps=getattr(client, method_name))
    monkeypatch.setattr(client, method_name, spy)
    return spy
