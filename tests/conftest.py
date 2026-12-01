from collections.abc import Iterator

import pytest

from kant4.observability import clear_trace_recorder_cache, langfuse_sdk
from tests.observability.fakes import FakeLangfuseHub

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
