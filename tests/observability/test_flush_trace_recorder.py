import logging

import pytest
from pydantic import SecretStr

from kant4.observability import create_trace_recorder, flush_trace_recorder
from kant4.util import ObservabilitySettings, Settings
from tests.observability.fakes import FakeLangfuseHub

PUBLIC_KEY = "public-value-for-tests"
PRIVATE_KEY = "private-value-for-tests"
HOST = "https://trace.invalid"


def build_enabled_settings() -> Settings:
    return Settings(
        observability=ObservabilitySettings(
            enabled=True,
            public_key=SecretStr(PUBLIC_KEY),
            secret_key=SecretStr(PRIVATE_KEY),
            host=HOST,
        )
    )


def count_flushes(hub: FakeLangfuseHub) -> int:
    return sum(1 for call in hub.clients[0].calls if call.method == "flush")


def test_flush_trace_recorder_flushes_the_langfuse_client_once(
    fake_langfuse_hub: FakeLangfuseHub,
) -> None:
    settings = build_enabled_settings()
    create_trace_recorder(settings)
    flush_trace_recorder(settings)
    assert count_flushes(fake_langfuse_hub) == 1


def test_flush_trace_recorder_does_not_build_a_client_when_none_exists(
    fake_langfuse_hub: FakeLangfuseHub,
) -> None:
    flush_trace_recorder(build_enabled_settings())
    assert fake_langfuse_hub.creation_attempts == 0


def test_flush_trace_recorder_does_nothing_when_observability_is_off(
    fake_langfuse_hub: FakeLangfuseHub,
) -> None:
    flush_trace_recorder(Settings())
    assert fake_langfuse_hub.creation_attempts == 0


def test_flush_trace_recorder_logs_a_named_failure_and_does_not_raise(
    fake_langfuse_hub: FakeLangfuseHub,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = build_enabled_settings()
    create_trace_recorder(settings)

    def fail_flush() -> None:
        raise RuntimeError("flush failed")

    monkeypatch.setattr(fake_langfuse_hub.clients[0], "flush", fail_flush)
    caplog.set_level(logging.WARNING)
    flush_trace_recorder(settings)
    assert "action=flush_traces error=LangfuseFlushError" in caplog.text
    assert PRIVATE_KEY not in caplog.text
