import json
import logging
from collections.abc import Callable
from dataclasses import dataclass

import pytest

from kant4.observability import (
    LangfuseFailureRecordError,
    LangfuseFlushError,
    LangfuseModelInputRecordError,
    LangfuseModelResponseRecordError,
    LangfuseRetrievalRecordError,
    LangfuseTraceCloseError,
    LangfuseTraceOpenError,
    LangfuseTraceRecorder,
    TraceNotOpenError,
    TraceRecordingError,
)
from kant4.observability.langfuse_recorder import (
    CLOSE_REQUEST_TRACE_ACTION,
    FLUSH_TRACES_ACTION,
    OPEN_REQUEST_TRACE_ACTION,
    RECORD_FAILURE_ACTION,
    RECORD_MODEL_INPUT_ACTION,
    RECORD_MODEL_RESPONSE_ACTION,
    RECORD_RETRIEVAL_ACTION,
)
from kant4.observability.trace_client import ObservationUpdate
from kant4.observability.trace_payloads import (
    build_generation_metadata_payload,
    build_messages_payload,
    build_query_meta_payload,
    build_retrieval_input_payload,
    build_retrieval_metadata_payload,
    build_retrieval_output_payload,
)
from kant4.shared_model.interfaces import TraceRecorder
from kant4.shared_model.types import ErrorCode, TokenUsage
from tests.observability.builders import read_logged_error
from tests.observability.conformance import (
    assert_trace_recorder_conforms,
    assert_trace_recorder_ignores_missing_trace_id,
)
from tests.observability.fakes import (
    CHILD_GENERATION_KIND,
    CHILD_SPAN_KIND,
    CREATE_TRACE_ID_OPERATION,
    END_OBSERVATION_OPERATION,
    FLUSH_TRACES_OPERATION,
    ROOT_SPAN_KIND,
    START_CHILD_GENERATION_OPERATION,
    START_CHILD_SPAN_OPERATION,
    START_ROOT_SPAN_OPERATION,
    UPDATE_OBSERVATION_OPERATION,
    FakeTraceClient,
)
from tests.shared_model.factories import (
    build_model_input,
    build_model_ref,
    build_model_response,
    build_query_meta,
    build_retrieval_request,
    build_retrieval_result,
)

RECORDER_LOGGER_NAME = "kant4.observability.langfuse_recorder"
REQUEST_ID = "request-1"
CREDENTIAL_VALUE = "sk-lf-secret-for-tests"
QUESTION = f"배송 문의 {CREDENTIAL_VALUE}"
ANSWER_TEXT = build_model_response().text
FORBIDDEN_LOG_TEXTS = (QUESTION, CREDENTIAL_VALUE, ANSWER_TEXT)
UNKNOWN_TRACE_ID = "unknown-trace"

RecordTrigger = Callable[[LangfuseTraceRecorder, str], None]


@dataclass(frozen=True)
class ErrorPathCase:
    action: str
    failing_operation: str
    error_type: type[TraceRecordingError]
    trigger: RecordTrigger


def trigger_retrieval(recorder: LangfuseTraceRecorder, trace_id: str) -> None:
    recorder.record_retrieval(
        trace_id, build_retrieval_request(), build_retrieval_result()
    )


def trigger_model_input(recorder: LangfuseTraceRecorder, trace_id: str) -> None:
    recorder.record_model_input(trace_id, build_model_input())


def trigger_model_response(recorder: LangfuseTraceRecorder, trace_id: str) -> None:
    recorder.record_model_response(trace_id, build_model_ref(), build_model_response())


def trigger_failure(recorder: LangfuseTraceRecorder, trace_id: str) -> None:
    recorder.record_failure(trace_id, ErrorCode.MODEL_TIMEOUT)


def trigger_close(recorder: LangfuseTraceRecorder, trace_id: str) -> None:
    recorder.close_request_trace(trace_id, build_query_meta())


ACTION_TRIGGERS: dict[str, RecordTrigger] = {
    RECORD_RETRIEVAL_ACTION: trigger_retrieval,
    RECORD_MODEL_INPUT_ACTION: trigger_model_input,
    RECORD_MODEL_RESPONSE_ACTION: trigger_model_response,
    RECORD_FAILURE_ACTION: trigger_failure,
    CLOSE_REQUEST_TRACE_ACTION: trigger_close,
}

ERROR_PATH_CASES = [
    pytest.param(
        ErrorPathCase(
            RECORD_RETRIEVAL_ACTION,
            START_CHILD_SPAN_OPERATION,
            LangfuseRetrievalRecordError,
            trigger_retrieval,
        ),
        id="retrieval-start",
    ),
    pytest.param(
        ErrorPathCase(
            RECORD_RETRIEVAL_ACTION,
            UPDATE_OBSERVATION_OPERATION,
            LangfuseRetrievalRecordError,
            trigger_retrieval,
        ),
        id="retrieval-update",
    ),
    pytest.param(
        ErrorPathCase(
            RECORD_MODEL_INPUT_ACTION,
            START_CHILD_GENERATION_OPERATION,
            LangfuseModelInputRecordError,
            trigger_model_input,
        ),
        id="model-input-start",
    ),
    pytest.param(
        ErrorPathCase(
            RECORD_MODEL_RESPONSE_ACTION,
            UPDATE_OBSERVATION_OPERATION,
            LangfuseModelResponseRecordError,
            trigger_model_response,
        ),
        id="model-response-update",
    ),
    pytest.param(
        ErrorPathCase(
            RECORD_MODEL_RESPONSE_ACTION,
            END_OBSERVATION_OPERATION,
            LangfuseModelResponseRecordError,
            trigger_model_response,
        ),
        id="model-response-end",
    ),
    pytest.param(
        ErrorPathCase(
            RECORD_FAILURE_ACTION,
            UPDATE_OBSERVATION_OPERATION,
            LangfuseFailureRecordError,
            trigger_failure,
        ),
        id="failure-update",
    ),
    pytest.param(
        ErrorPathCase(
            CLOSE_REQUEST_TRACE_ACTION,
            UPDATE_OBSERVATION_OPERATION,
            LangfuseTraceCloseError,
            trigger_close,
        ),
        id="close-update",
    ),
    pytest.param(
        ErrorPathCase(
            CLOSE_REQUEST_TRACE_ACTION,
            END_OBSERVATION_OPERATION,
            LangfuseTraceCloseError,
            trigger_close,
        ),
        id="close-end",
    ),
]


def build_recorder() -> tuple[LangfuseTraceRecorder, FakeTraceClient]:
    client = FakeTraceClient()
    return LangfuseTraceRecorder(client), client


def open_trace_with_open_generation(recorder: LangfuseTraceRecorder) -> str:
    trace_id = recorder.open_request_trace(REQUEST_ID, QUESTION)
    assert trace_id is not None
    recorder.record_model_input(trace_id, build_model_input())
    return trace_id


def find_warning_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.name == RECORDER_LOGGER_NAME and record.levelno == logging.WARNING
    ]


def assert_one_warning_names_action_and_error(
    caplog: pytest.LogCaptureFixture,
    action: str,
    error_type: type[TraceRecordingError],
) -> logging.LogRecord:
    warning_records = find_warning_records(caplog)
    assert len(warning_records) == 1
    message = warning_records[0].getMessage()
    assert action in message
    assert error_type.__name__ in message
    assert isinstance(read_logged_error(warning_records[0]), error_type)
    return warning_records[0]


def assert_log_keeps_sensitive_texts_out(caplog: pytest.LogCaptureFixture) -> None:
    for forbidden_text in FORBIDDEN_LOG_TEXTS:
        assert forbidden_text not in caplog.text


def test_langfuse_trace_recorder_satisfies_trace_recorder_protocol() -> None:
    assert isinstance(build_recorder()[0], TraceRecorder)


def test_langfuse_trace_recorder_conforms_to_trace_recorder_contract() -> None:
    recorder, _ = build_recorder()
    assert_trace_recorder_conforms(recorder)
    assert recorder.count_open_traces() == 0


def test_langfuse_trace_recorder_ignores_missing_trace_id() -> None:
    recorder, client = build_recorder()
    assert_trace_recorder_ignores_missing_trace_id(recorder)
    assert client.observations == []
    assert recorder.count_open_traces() == 0


def test_open_request_trace_seeds_trace_id_with_request_id() -> None:
    recorder, client = build_recorder()
    trace_id = recorder.open_request_trace(REQUEST_ID, QUESTION)
    assert trace_id == f"trace-{REQUEST_ID}"
    assert client.seeds == [REQUEST_ID]
    assert recorder.count_open_traces() == 1


def test_open_request_trace_opens_root_span_with_question_and_request_id() -> None:
    recorder, client = build_recorder()
    recorder.open_request_trace(REQUEST_ID, QUESTION)
    root = client.find_observation("qa-query")
    assert root.kind == ROOT_SPAN_KIND
    assert root.input_value == QUESTION
    assert root.metadata == {"request_id": REQUEST_ID}
    assert root.end_count == 0


def test_full_flow_records_root_and_child_steps_in_the_documented_structure() -> None:
    recorder, client = build_recorder()
    request, result = build_retrieval_request(), build_retrieval_result()
    model_input, meta = build_model_input(), build_query_meta()
    response = build_model_response()
    trace_id = recorder.open_request_trace(REQUEST_ID, QUESTION)
    recorder.record_retrieval(trace_id, request, result)
    recorder.record_model_input(trace_id, model_input)
    recorder.record_model_response(trace_id, build_model_ref(), response)
    recorder.close_request_trace(trace_id, meta)

    root, retrieve, generation = client.observations
    assert [record.name for record in client.observations] == [
        "qa-query",
        "retrieve",
        "generate-answer",
    ]
    assert retrieve.kind == CHILD_SPAN_KIND
    assert retrieve.parent is root
    assert retrieve.input_value == build_retrieval_input_payload(request)
    assert retrieve.metadata == build_retrieval_metadata_payload(result)
    assert retrieve.updates == [
        ObservationUpdate(output=build_retrieval_output_payload(result))
    ]
    assert generation.kind == CHILD_GENERATION_KIND
    assert generation.parent is root
    assert generation.input_value == build_messages_payload(model_input)
    assert generation.metadata == build_generation_metadata_payload(model_input)
    assert generation.updates == [
        ObservationUpdate(
            output=response.text,
            metadata={
                "status": "completed",
                "latency_ms": None,
                "model_name": "fake-model",
                "model_role": "base",
                "adapter_commit_sha": None,
            },
            model="fake-model",
            usage_details={"input": 1},
        )
    ]
    meta_payload = build_query_meta_payload(meta)
    assert root.updates == [
        ObservationUpdate(output=meta_payload, metadata=meta_payload)
    ]
    assert [record.end_count for record in client.observations] == [1, 1, 1]
    assert recorder.count_open_traces() == 0


def test_flow_never_flushes_on_the_request_path() -> None:
    recorder, client = build_recorder()
    assert_trace_recorder_conforms(recorder)
    assert client.flush_count == 0


def test_retrieval_record_keeps_chunk_body_out_of_the_trace() -> None:
    recorder, client = build_recorder()
    trace_id = recorder.open_request_trace(REQUEST_ID, QUESTION)
    result = build_retrieval_result()
    recorder.record_retrieval(trace_id, build_retrieval_request(), result)
    retrieve = client.find_observation("retrieve")
    recorded_text = json.dumps(
        [retrieve.input_value, dict(retrieve.metadata), retrieve.updates[0].output],
        ensure_ascii=False,
    )
    assert result.chunks[0].chunk.text not in recorded_text
    assert "doc-1#0" in recorded_text


@pytest.mark.parametrize(
    ("token_usage", "expected_usage_details"),
    [
        (None, None),
        (TokenUsage(), None),
        (TokenUsage(input_tokens=1), {"input": 1}),
        (TokenUsage(output_tokens=2), {"output": 2}),
        (TokenUsage(input_tokens=1, output_tokens=2), {"input": 1, "output": 2}),
    ],
)
def test_model_response_keeps_unknown_tokens_out_instead_of_zero(
    token_usage: TokenUsage | None, expected_usage_details: dict[str, int] | None
) -> None:
    recorder, client = build_recorder()
    trace_id = open_trace_with_open_generation(recorder)
    response = build_model_response().model_copy(update={"token_usage": token_usage})
    recorder.record_model_response(trace_id, build_model_ref(), response)
    generation = client.find_observation("generate-answer")
    assert generation.updates[0].usage_details == expected_usage_details


def test_model_response_without_recorded_input_still_records_a_generation() -> None:
    recorder, client = build_recorder()
    trace_id = recorder.open_request_trace(REQUEST_ID, QUESTION)
    trigger_model_response(recorder, trace_id or "")
    generation = client.find_observation("generate-answer")
    assert generation.kind == CHILD_GENERATION_KIND
    assert generation.input_value is None
    assert generation.updates[0].output == ANSWER_TEXT
    assert generation.end_count == 1


def test_record_failure_marks_root_as_error_with_error_code() -> None:
    recorder, client = build_recorder()
    trace_id = recorder.open_request_trace(REQUEST_ID, QUESTION)
    recorder.record_failure(trace_id, ErrorCode.MODEL_FAILED)
    root = client.find_observation("qa-query")
    assert root.updates == [
        ObservationUpdate(level="ERROR", status_message="model_failed")
    ]
    assert root.end_count == 0


def test_close_after_failure_does_not_reset_the_error_level() -> None:
    recorder, client = build_recorder()
    trace_id = recorder.open_request_trace(REQUEST_ID, QUESTION)
    recorder.record_failure(trace_id, ErrorCode.MODEL_FAILED)
    recorder.close_request_trace(trace_id, build_query_meta())
    root = client.find_observation("qa-query")
    assert root.updates[-1].level is None
    assert root.updates[-1].status_message is None
    assert root.end_count == 1


def test_close_ends_generation_left_open_before_the_root() -> None:
    recorder, client = build_recorder()
    trace_id = open_trace_with_open_generation(recorder)
    recorder.close_request_trace(trace_id, build_query_meta())
    generation = client.find_observation("generate-answer")
    assert generation.updates == [ObservationUpdate()]
    assert generation.end_count == 1
    assert client.find_observation("qa-query").end_count == 1


def test_close_marks_generation_left_open_after_a_failure_as_error() -> None:
    recorder, client = build_recorder()
    trace_id = open_trace_with_open_generation(recorder)
    recorder.record_failure(trace_id, ErrorCode.MODEL_TIMEOUT)
    recorder.close_request_trace(trace_id, build_query_meta())
    generation = client.find_observation("generate-answer")
    assert generation.updates == [
        ObservationUpdate(level="ERROR", status_message="model_timeout")
    ]
    assert generation.end_count == 1


def test_close_forgets_the_trace_so_a_second_close_is_reported_as_not_open(
    caplog: pytest.LogCaptureFixture,
) -> None:
    recorder, _ = build_recorder()
    trace_id = recorder.open_request_trace(REQUEST_ID, QUESTION)
    assert trace_id is not None
    trigger_close(recorder, trace_id)
    caplog.set_level(logging.WARNING)
    trigger_close(recorder, trace_id)
    assert_one_warning_names_action_and_error(
        caplog, CLOSE_REQUEST_TRACE_ACTION, TraceNotOpenError
    )


def test_flush_traces_flushes_the_client_once() -> None:
    recorder, client = build_recorder()
    recorder.flush_traces()
    assert client.flush_count == 1


@pytest.mark.parametrize(
    "failing_operation", [CREATE_TRACE_ID_OPERATION, START_ROOT_SPAN_OPERATION]
)
def test_open_request_trace_returns_none_and_logs_when_sdk_fails(
    failing_operation: str, caplog: pytest.LogCaptureFixture
) -> None:
    recorder, client = build_recorder()
    client.failing_operations.add(failing_operation)
    caplog.set_level(logging.WARNING)
    assert recorder.open_request_trace(REQUEST_ID, QUESTION) is None
    warning = assert_one_warning_names_action_and_error(
        caplog, OPEN_REQUEST_TRACE_ACTION, LangfuseTraceOpenError
    )
    assert f"request_id={REQUEST_ID}" in warning.getMessage()
    assert isinstance(read_logged_error(warning).__cause__, RuntimeError)
    assert recorder.count_open_traces() == 0
    assert_log_keeps_sensitive_texts_out(caplog)


@pytest.mark.parametrize("case", ERROR_PATH_CASES)
def test_recording_returns_normally_and_logs_named_error_when_sdk_fails(
    case: ErrorPathCase, caplog: pytest.LogCaptureFixture
) -> None:
    recorder, client = build_recorder()
    trace_id = open_trace_with_open_generation(recorder)
    client.failing_operations.add(case.failing_operation)
    caplog.set_level(logging.WARNING)
    case.trigger(recorder, trace_id)
    warning = assert_one_warning_names_action_and_error(
        caplog, case.action, case.error_type
    )
    assert f"trace_id={trace_id}" in warning.getMessage()
    assert isinstance(read_logged_error(warning).__cause__, RuntimeError)
    assert_log_keeps_sensitive_texts_out(caplog)


def test_flush_traces_logs_flush_error_without_raising(
    caplog: pytest.LogCaptureFixture,
) -> None:
    recorder, client = build_recorder()
    client.failing_operations.add(FLUSH_TRACES_OPERATION)
    caplog.set_level(logging.WARNING)
    recorder.flush_traces()
    assert_one_warning_names_action_and_error(
        caplog, FLUSH_TRACES_ACTION, LangfuseFlushError
    )
    assert_log_keeps_sensitive_texts_out(caplog)


@pytest.mark.parametrize("action", list(ACTION_TRIGGERS))
def test_unknown_trace_id_logs_trace_not_open_error_without_raising(
    action: str, caplog: pytest.LogCaptureFixture
) -> None:
    recorder, client = build_recorder()
    caplog.set_level(logging.WARNING)
    ACTION_TRIGGERS[action](recorder, UNKNOWN_TRACE_ID)
    warning = assert_one_warning_names_action_and_error(
        caplog, action, TraceNotOpenError
    )
    assert f"trace_id={UNKNOWN_TRACE_ID}" in warning.getMessage()
    assert client.observations == []
    assert_log_keeps_sensitive_texts_out(caplog)


def test_failed_close_still_ends_the_root_and_forgets_the_trace(
    caplog: pytest.LogCaptureFixture,
) -> None:
    recorder, client = build_recorder()
    trace_id = open_trace_with_open_generation(recorder)
    client.failing_operations.add(UPDATE_OBSERVATION_OPERATION)
    caplog.set_level(logging.WARNING)
    trigger_close(recorder, trace_id)
    assert client.find_observation("qa-query").end_count == 1
    assert client.find_observation("generate-answer").end_count == 1
    assert recorder.count_open_traces() == 0


def test_failed_retrieval_update_still_ends_the_started_step(
    caplog: pytest.LogCaptureFixture,
) -> None:
    recorder, client = build_recorder()
    trace_id = recorder.open_request_trace(REQUEST_ID, QUESTION)
    assert trace_id is not None
    client.failing_operations.add(UPDATE_OBSERVATION_OPERATION)
    caplog.set_level(logging.WARNING)
    trigger_retrieval(recorder, trace_id)
    assert client.find_observation("retrieve").end_count == 1


def test_failed_model_response_still_ends_the_generation_and_closes_the_slot(
    caplog: pytest.LogCaptureFixture,
) -> None:
    recorder, client = build_recorder()
    trace_id = open_trace_with_open_generation(recorder)
    client.failing_operations.add(UPDATE_OBSERVATION_OPERATION)
    caplog.set_level(logging.WARNING)
    trigger_model_response(recorder, trace_id)
    client.failing_operations.clear()
    trigger_close(recorder, trace_id)
    assert client.find_observation("generate-answer").end_count == 1
