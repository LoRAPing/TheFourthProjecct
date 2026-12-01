from kant4.shared_model.interfaces import TraceRecorder
from kant4.shared_model.types import ErrorCode
from tests.shared_model.factories import (
    build_model_input,
    build_model_ref,
    build_model_response,
    build_query_meta,
    build_retrieval_request,
    build_retrieval_result,
)

SAMPLE_REQUEST_ID = "request-1"
SAMPLE_QUESTION = "배송 지연 보상은 어떻게 받나요?"


def record_every_event(recorder: TraceRecorder, trace_id: str | None) -> None:
    recorder.record_retrieval(
        trace_id, build_retrieval_request(), build_retrieval_result()
    )
    recorder.record_model_input(trace_id, build_model_input())
    recorder.record_model_response(trace_id, build_model_ref(), build_model_response())
    recorder.record_failure(trace_id, ErrorCode.MODEL_FAILED)
    recorder.close_request_trace(trace_id, build_query_meta())


def assert_trace_recorder_conforms(recorder: TraceRecorder) -> None:
    assert isinstance(recorder, TraceRecorder)
    opened_trace_id = recorder.open_request_trace(SAMPLE_REQUEST_ID, SAMPLE_QUESTION)
    assert opened_trace_id is None or opened_trace_id
    record_every_event(recorder, opened_trace_id)


def assert_trace_recorder_ignores_missing_trace_id(recorder: TraceRecorder) -> None:
    record_every_event(recorder, None)
