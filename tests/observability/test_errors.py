import pytest

from kant4.observability import (
    LangfuseClientInitializationError,
    LangfuseFailureRecordError,
    LangfuseFlushError,
    LangfuseModelInputRecordError,
    LangfuseModelResponseRecordError,
    LangfuseRetrievalRecordError,
    LangfuseTraceCloseError,
    LangfuseTraceOpenError,
    TraceNotOpenError,
    TraceRecordingError,
    wrap_langfuse_errors,
)

NAMED_ERROR_TYPES = [
    LangfuseClientInitializationError,
    LangfuseTraceOpenError,
    LangfuseRetrievalRecordError,
    LangfuseModelInputRecordError,
    LangfuseModelResponseRecordError,
    LangfuseFailureRecordError,
    LangfuseTraceCloseError,
    LangfuseFlushError,
    TraceNotOpenError,
]
ACTION_LABEL = "record_retrieval"


@pytest.mark.parametrize("error_type", NAMED_ERROR_TYPES)
def test_named_errors_derive_from_trace_recording_error(
    error_type: type[TraceRecordingError],
) -> None:
    assert issubclass(error_type, TraceRecordingError)
    assert issubclass(TraceRecordingError, Exception)


@pytest.mark.parametrize("error_type", NAMED_ERROR_TYPES)
def test_named_errors_keep_their_message(
    error_type: type[TraceRecordingError],
) -> None:
    error = error_type("원인과 확인할 곳")
    assert error.message == "원인과 확인할 곳"
    assert str(error) == "원인과 확인할 곳"


def test_wrap_langfuse_errors_passes_through_when_nothing_fails() -> None:
    executed_steps: list[str] = []
    with wrap_langfuse_errors(LangfuseFlushError, ACTION_LABEL):
        executed_steps.append("done")
    assert executed_steps == ["done"]


def test_wrap_langfuse_errors_translates_sdk_error_into_requested_error() -> None:
    sdk_error = RuntimeError("sdk exploded")
    with (
        pytest.raises(LangfuseRetrievalRecordError) as raised,
        wrap_langfuse_errors(LangfuseRetrievalRecordError, ACTION_LABEL),
    ):
        raise sdk_error
    assert raised.value.__cause__ is sdk_error


def test_wrap_langfuse_errors_message_names_action_and_next_place_to_look() -> None:
    with (
        pytest.raises(LangfuseTraceOpenError) as raised,
        wrap_langfuse_errors(LangfuseTraceOpenError, ACTION_LABEL),
    ):
        raise OSError("connection refused")
    assert ACTION_LABEL in raised.value.message
    assert "확인한다" in raised.value.message
    assert "connection refused" not in raised.value.message


def test_wrap_langfuse_errors_keeps_already_named_errors_untouched() -> None:
    named_error = TraceNotOpenError("이미 이름 있는 오류")
    with (
        pytest.raises(TraceNotOpenError) as raised,
        wrap_langfuse_errors(LangfuseTraceCloseError, ACTION_LABEL),
    ):
        raise named_error
    assert raised.value is named_error


def test_wrap_langfuse_errors_does_not_swallow_keyboard_interrupt() -> None:
    with (
        pytest.raises(KeyboardInterrupt),
        wrap_langfuse_errors(LangfuseTraceCloseError, ACTION_LABEL),
    ):
        raise KeyboardInterrupt
