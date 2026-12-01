import logging
from collections.abc import Callable
from pathlib import Path

import pytest

from kant4.app.api.readiness import (
    READINESS_POLL_INTERVAL_SECONDS,
    ServiceReadiness,
    build_unready_readiness,
    inspect_service_readiness,
)
from kant4.shared_model.types import RetrievalMode
from kant4.util import (
    EmbeddingSettings,
    IndexSettings,
    ModelEndpointSettings,
    RetrievalModeSetting,
    RetrievalSettings,
    Settings,
)
from tests.rag.builders import FIXTURE_INDEX_NAME, build_manifest_for_settings

READINESS_LOGGER_NAME = "kant4.app.api.readiness"
SHORT_WAIT_SECONDS = 1
LONG_WAIT_SECONDS = 7


def find_readiness_messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == READINESS_LOGGER_NAME
    ]


def test_inspect_service_readiness_is_ready_on_a_written_index(
    indexed_settings: Settings,
) -> None:
    readiness = inspect_service_readiness(indexed_settings)
    assert readiness.index_ready
    assert readiness.services is not None
    assert readiness.index_name == FIXTURE_INDEX_NAME
    assert readiness.services.manifest.index_name == FIXTURE_INDEX_NAME


def test_inspect_service_readiness_is_not_ready_without_index_and_logs_it(
    app_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    readiness = inspect_service_readiness(app_settings)
    assert not readiness.index_ready
    assert readiness.services is None
    assert readiness.index_name == FIXTURE_INDEX_NAME
    messages = find_readiness_messages(caplog)
    assert len(messages) == 1
    assert FIXTURE_INDEX_NAME in messages[0]


def test_inspect_service_readiness_is_not_ready_when_embedder_differs_and_logs_cause(
    indexed_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    other_embedding = EmbeddingSettings(
        endpoint=ModelEndpointSettings(model_name="another-embedding"),
        max_input_tokens=indexed_settings.embedding.max_input_tokens,
    )
    other_settings = indexed_settings.model_copy(update={"embedding": other_embedding})
    readiness = inspect_service_readiness(other_settings)
    assert not readiness.index_ready
    messages = find_readiness_messages(caplog)
    assert len(messages) == 1
    assert "임베더" in messages[0]


def test_inspect_service_readiness_is_not_ready_when_index_file_is_broken(
    indexed_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    index_file = indexed_settings.index.directory / f"{FIXTURE_INDEX_NAME}.json"
    index_file.write_text("{ broken", encoding="utf-8")
    readiness = inspect_service_readiness(indexed_settings)
    assert not readiness.index_ready
    assert len(find_readiness_messages(caplog)) == 1


def test_inspect_service_readiness_keeps_default_mode_from_settings(
    tmp_path: Path,
) -> None:
    settings = Settings(
        retrieval=RetrievalSettings(default_mode=RetrievalModeSetting.NAIVE),
        index=IndexSettings(directory=tmp_path),
    )
    readiness = inspect_service_readiness(settings)
    assert readiness.default_retrieval_mode is RetrievalMode.NAIVE


def test_build_unready_readiness_has_no_services_and_the_configured_index_name() -> (
    None
):
    readiness = build_unready_readiness(Settings())
    assert isinstance(readiness, ServiceReadiness)
    assert readiness.services is None
    assert not readiness.index_ready
    assert readiness.index_name == Settings().index.name
    assert readiness.default_retrieval_mode is RetrievalMode.HYBRID


class FakeClock:
    def __init__(self, on_wait: Callable[[], object] | None = None) -> None:
        self.now_seconds = 100.0
        self.waited_seconds: list[float] = []
        self._on_wait = on_wait

    def read_clock_seconds(self) -> float:
        return self.now_seconds

    def wait_before_next_check(self, seconds: float) -> None:
        self.waited_seconds.append(seconds)
        self.now_seconds += seconds
        if self._on_wait is not None:
            self._on_wait()


def build_settings_with_wait(settings: Settings, wait_seconds: int) -> Settings:
    waiting_index = settings.index.model_copy(update={"wait_seconds": wait_seconds})
    return settings.model_copy(update={"index": waiting_index})


def inspect_with_clock(settings: Settings, clock: FakeClock) -> ServiceReadiness:
    return inspect_service_readiness(
        settings, clock.wait_before_next_check, clock.read_clock_seconds
    )


def test_inspect_service_readiness_does_not_wait_when_wait_seconds_is_zero(
    app_settings: Settings,
) -> None:
    clock = FakeClock()
    readiness = inspect_with_clock(app_settings, clock)
    assert not readiness.index_ready
    assert clock.waited_seconds == []


def test_inspect_service_readiness_does_not_wait_when_index_is_ready(
    indexed_settings: Settings,
) -> None:
    clock = FakeClock()
    readiness = inspect_with_clock(
        build_settings_with_wait(indexed_settings, LONG_WAIT_SECONDS), clock
    )
    assert readiness.index_ready
    assert clock.waited_seconds == []


def test_inspect_service_readiness_waits_in_poll_intervals_until_the_deadline(
    app_settings: Settings,
) -> None:
    clock = FakeClock()
    readiness = inspect_with_clock(
        build_settings_with_wait(app_settings, LONG_WAIT_SECONDS), clock
    )
    assert not readiness.index_ready
    assert clock.waited_seconds == [
        READINESS_POLL_INTERVAL_SECONDS,
        READINESS_POLL_INTERVAL_SECONDS,
        READINESS_POLL_INTERVAL_SECONDS,
        LONG_WAIT_SECONDS - 3 * READINESS_POLL_INTERVAL_SECONDS,
    ]
    assert sum(clock.waited_seconds) == LONG_WAIT_SECONDS


def test_inspect_service_readiness_shortens_the_last_wait_to_the_remaining_time(
    app_settings: Settings,
) -> None:
    clock = FakeClock()
    inspect_with_clock(
        build_settings_with_wait(app_settings, SHORT_WAIT_SECONDS), clock
    )
    assert clock.waited_seconds == [SHORT_WAIT_SECONDS]


def test_inspect_service_readiness_logs_one_warning_after_waiting_in_vain(
    app_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    inspect_with_clock(
        build_settings_with_wait(app_settings, LONG_WAIT_SECONDS), FakeClock()
    )
    messages = find_readiness_messages(caplog)
    assert len(messages) == 1
    assert FIXTURE_INDEX_NAME in messages[0]
    assert "index_ready=false" in messages[0]


def test_inspect_service_readiness_becomes_ready_when_index_appears_while_waiting(
    app_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    clock = FakeClock(on_wait=lambda: build_manifest_for_settings(app_settings))
    readiness = inspect_with_clock(
        build_settings_with_wait(app_settings, LONG_WAIT_SECONDS), clock
    )
    assert readiness.index_ready
    assert clock.waited_seconds == [READINESS_POLL_INTERVAL_SECONDS]
    assert find_readiness_messages(caplog) == []


def test_inspect_service_readiness_logs_each_wait_at_info_level(
    app_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    inspect_with_clock(
        build_settings_with_wait(app_settings, SHORT_WAIT_SECONDS), FakeClock()
    )
    info_messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == READINESS_LOGGER_NAME and record.levelno == logging.INFO
    ]
    assert len(info_messages) == 1
    assert FIXTURE_INDEX_NAME in info_messages[0]
