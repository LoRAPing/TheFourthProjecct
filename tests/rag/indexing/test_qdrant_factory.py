import logging
from typing import ClassVar

import pytest

from kant4.rag.indexing import (
    IndexStore,
    QdrantClientCreationError,
    QdrantIndexStore,
    create_qdrant_index_store,
    qdrant_factory,
)
from kant4.shared_model.errors import IndexNotReadyError

SAMPLE_URL = "http://qdrant.invalid:6333"
FRACTIONAL_TIMEOUT_SECONDS = 2.5
ROUNDED_UP_TIMEOUT_SECONDS = 3


class RecordingQdrantClient:
    created_arguments: ClassVar[list[dict[str, object]]] = []

    def __init__(self, **keyword_arguments: object) -> None:
        self.created_arguments.append(keyword_arguments)


class RefusingQdrantClient:
    def __init__(self, **keyword_arguments: object) -> None:
        raise ValueError("bad url http://kant:hunter2@qdrant:6333")


@pytest.fixture(autouse=True)
def reset_recorded_arguments() -> None:
    RecordingQdrantClient.created_arguments = []


def test_create_qdrant_index_store_returns_a_store_without_connecting() -> None:
    store = create_qdrant_index_store(SAMPLE_URL, FRACTIONAL_TIMEOUT_SECONDS)
    assert isinstance(store, QdrantIndexStore)
    assert isinstance(store, IndexStore)


def test_create_qdrant_index_store_gives_the_client_url_and_rounded_up_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(qdrant_factory, "QdrantClient", RecordingQdrantClient)
    create_qdrant_index_store(SAMPLE_URL, FRACTIONAL_TIMEOUT_SECONDS)
    assert RecordingQdrantClient.created_arguments == [
        {
            "url": SAMPLE_URL,
            "timeout": ROUNDED_UP_TIMEOUT_SECONDS,
            "check_compatibility": False,
        }
    ]


def test_create_qdrant_index_store_turns_client_failure_into_named_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(qdrant_factory, "QdrantClient", RefusingQdrantClient)
    caplog.set_level(logging.WARNING)
    with pytest.raises(QdrantClientCreationError) as raised:
        create_qdrant_index_store(SAMPLE_URL, FRACTIONAL_TIMEOUT_SECONDS)
    assert isinstance(raised.value, IndexNotReadyError)
    assert isinstance(raised.value.__cause__, ValueError)
    message = caplog.records[0].getMessage()
    assert "action=create_qdrant_client" in message
    assert "error=QdrantClientCreationError" in message
    assert "hunter2" not in caplog.text
