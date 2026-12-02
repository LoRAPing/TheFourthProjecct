from collections.abc import Iterator

import pytest

from kant4.observability import clear_trace_recorder_cache, langfuse_sdk
from kant4.rag.session import clear_session_store_cache, store_factory
from tests.observability.fakes import FakeLangfuseHub
from tests.rag.session.fakes import FakeSessionDatabase

pytest.register_assert_rewrite("tests.model_client.conformance")
pytest.register_assert_rewrite("tests.observability.conformance")
pytest.register_assert_rewrite("tests.rag.conformance")


@pytest.fixture
def fake_langfuse_hub(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeLangfuseHub]:
    hub = FakeLangfuseHub()
    monkeypatch.setattr(langfuse_sdk, "Langfuse", hub.create_client)
    clear_trace_recorder_cache()
    yield hub
    clear_trace_recorder_cache()


@pytest.fixture
def fake_session_database(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[FakeSessionDatabase]:
    database = FakeSessionDatabase()
    monkeypatch.setattr(store_factory, "LazyPostgresPool", database.create_pool)
    clear_session_store_cache()
    yield database
    clear_session_store_cache()
