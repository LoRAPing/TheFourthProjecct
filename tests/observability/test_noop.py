from kant4.observability import NoopTraceRecorder
from kant4.shared_model.interfaces import TraceRecorder
from tests.observability.conformance import (
    assert_trace_recorder_conforms,
    assert_trace_recorder_ignores_missing_trace_id,
)


def test_noop_trace_recorder_satisfies_trace_recorder_protocol() -> None:
    assert isinstance(NoopTraceRecorder(), TraceRecorder)


def test_noop_trace_recorder_conforms_to_trace_recorder_contract() -> None:
    assert_trace_recorder_conforms(NoopTraceRecorder())


def test_noop_trace_recorder_ignores_missing_trace_id() -> None:
    assert_trace_recorder_ignores_missing_trace_id(NoopTraceRecorder())


def test_open_request_trace_returns_none() -> None:
    assert NoopTraceRecorder().open_request_trace("request-1", "질문") is None
