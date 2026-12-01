from pydantic import SecretStr

from kant4.observability import NoopTraceRecorder, create_trace_recorder
from kant4.shared_model.interfaces import TraceRecorder
from kant4.util import ObservabilitySettings, Settings
from tests.observability.conformance import assert_trace_recorder_conforms


def test_create_trace_recorder_returns_noop_recorder_for_default_settings() -> None:
    recorder = create_trace_recorder(Settings())
    assert isinstance(recorder, TraceRecorder)
    assert isinstance(recorder, NoopTraceRecorder)


def test_create_trace_recorder_builds_recorder_conforming_to_contract() -> None:
    assert_trace_recorder_conforms(create_trace_recorder(Settings()))


def test_create_trace_recorder_returns_noop_recorder_even_when_enabled() -> None:
    observability = ObservabilitySettings(
        enabled=True,
        public_key=SecretStr("public-value"),
        secret_key=SecretStr("private-value"),
        host="https://trace.invalid",
    )
    recorder = create_trace_recorder(Settings(observability=observability))
    assert isinstance(recorder, NoopTraceRecorder)
