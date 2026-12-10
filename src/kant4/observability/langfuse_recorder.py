import logging
from collections.abc import Callable

from kant4.observability.errors import (
    LangfuseFailureRecordError,
    LangfuseFlushError,
    LangfuseModelInputRecordError,
    LangfuseModelResponseRecordError,
    LangfuseRetrievalRecordError,
    LangfuseTraceCloseError,
    LangfuseTraceOpenError,
    TraceRecordingError,
    wrap_langfuse_errors,
)
from kant4.observability.open_trace_store import OpenTrace, OpenTraceStore
from kant4.observability.trace_client import (
    ObservationUpdate,
    TraceClient,
    TraceObservation,
)
from kant4.observability.trace_payloads import (
    build_generation_metadata_payload,
    build_messages_payload,
    build_model_response_metadata_payload,
    build_query_meta_payload,
    build_request_metadata_payload,
    build_retrieval_input_payload,
    build_retrieval_metadata_payload,
    build_retrieval_output_payload,
    build_usage_details,
)
from kant4.shared_model.types import (
    ErrorCode,
    ModelInput,
    ModelRef,
    ModelResponse,
    QueryMeta,
    RetrievalRequest,
    RetrievalResult,
)

ROOT_SPAN_NAME = "qa-query"
RETRIEVE_SPAN_NAME = "retrieve"
GENERATE_ANSWER_NAME = "generate-answer"

OPEN_REQUEST_TRACE_ACTION = "open_request_trace"
RECORD_RETRIEVAL_ACTION = "record_retrieval"
RECORD_MODEL_INPUT_ACTION = "record_model_input"
RECORD_MODEL_RESPONSE_ACTION = "record_model_response"
RECORD_FAILURE_ACTION = "record_failure"
CLOSE_REQUEST_TRACE_ACTION = "close_request_trace"
FLUSH_TRACES_ACTION = "flush_traces"

logger = logging.getLogger(__name__)


def log_recording_failure(
    action: str, error: TraceRecordingError, reference: str
) -> None:
    logger.warning(
        "Langfuse 기록 실패 action=%s error=%s %s",
        action,
        type(error).__name__,
        reference,
        exc_info=error,
    )


class LangfuseTraceRecorder:
    def __init__(self, client: TraceClient) -> None:
        self._client = client
        self._open_traces = OpenTraceStore()

    def open_request_trace(self, request_id: str, question: str) -> str | None:
        try:
            return self._open_trace(request_id, question)
        except TraceRecordingError as error:
            log_recording_failure(
                OPEN_REQUEST_TRACE_ACTION, error, f"request_id={request_id}"
            )
            return None

    def record_retrieval(
        self,
        trace_id: str | None,
        request: RetrievalRequest,
        result: RetrievalResult,
    ) -> None:
        self._record_on_open_trace(
            RECORD_RETRIEVAL_ACTION,
            trace_id,
            lambda open_trace: self._write_retrieval(open_trace, request, result),
        )

    def record_model_input(self, trace_id: str | None, model_input: ModelInput) -> None:
        self._record_on_open_trace(
            RECORD_MODEL_INPUT_ACTION,
            trace_id,
            lambda open_trace: self._write_model_input(open_trace, model_input),
        )

    def record_model_response(
        self, trace_id: str | None, model_ref: ModelRef, response: ModelResponse
    ) -> None:
        self._record_on_open_trace(
            RECORD_MODEL_RESPONSE_ACTION,
            trace_id,
            lambda open_trace: self._write_model_response(
                open_trace, model_ref, response
            ),
        )

    def record_failure(self, trace_id: str | None, error_code: ErrorCode) -> None:
        self._record_on_open_trace(
            RECORD_FAILURE_ACTION,
            trace_id,
            lambda open_trace: self._write_failure(open_trace, error_code),
        )

    def close_request_trace(self, trace_id: str | None, meta: QueryMeta) -> None:
        if trace_id is None:
            return
        try:
            open_trace = self._open_traces.remove_open_trace(trace_id)
            self._end_open_trace(open_trace, meta)
        except TraceRecordingError as error:
            log_recording_failure(
                CLOSE_REQUEST_TRACE_ACTION, error, f"trace_id={trace_id}"
            )

    def flush_traces(self) -> None:
        try:
            with wrap_langfuse_errors(LangfuseFlushError, FLUSH_TRACES_ACTION):
                self._client.flush_traces()
        except TraceRecordingError as error:
            log_recording_failure(FLUSH_TRACES_ACTION, error, "scope=all_traces")

    def count_open_traces(self) -> int:
        return self._open_traces.count_open_traces()

    def _open_trace(self, request_id: str, question: str) -> str:
        with wrap_langfuse_errors(LangfuseTraceOpenError, OPEN_REQUEST_TRACE_ACTION):
            trace_id = self._client.create_trace_id(request_id)
            root = self._client.start_root_span(
                trace_id,
                ROOT_SPAN_NAME,
                question,
                build_request_metadata_payload(request_id),
            )
        self._open_traces.add_open_trace(trace_id, OpenTrace(request_id, root))
        return trace_id

    def _record_on_open_trace(
        self,
        action: str,
        trace_id: str | None,
        write_record: Callable[[OpenTrace], None],
    ) -> None:
        if trace_id is None:
            return
        try:
            write_record(self._open_traces.find_open_trace(trace_id))
        except TraceRecordingError as error:
            log_recording_failure(action, error, f"trace_id={trace_id}")

    def _write_retrieval(
        self,
        open_trace: OpenTrace,
        request: RetrievalRequest,
        result: RetrievalResult,
    ) -> None:
        with wrap_langfuse_errors(
            LangfuseRetrievalRecordError, RECORD_RETRIEVAL_ACTION
        ):
            retrieve_span = open_trace.root.start_child_span(
                RETRIEVE_SPAN_NAME,
                build_retrieval_input_payload(request),
                build_retrieval_metadata_payload(result),
            )
            update_and_end_observation(
                retrieve_span,
                ObservationUpdate(output=build_retrieval_output_payload(result)),
            )

    def _write_model_input(
        self, open_trace: OpenTrace, model_input: ModelInput
    ) -> None:
        with wrap_langfuse_errors(
            LangfuseModelInputRecordError, RECORD_MODEL_INPUT_ACTION
        ):
            open_trace.open_generation = open_trace.root.start_child_generation(
                GENERATE_ANSWER_NAME,
                build_messages_payload(model_input),
                build_generation_metadata_payload(model_input),
            )

    def _write_model_response(
        self, open_trace: OpenTrace, model_ref: ModelRef, response: ModelResponse
    ) -> None:
        with wrap_langfuse_errors(
            LangfuseModelResponseRecordError, RECORD_MODEL_RESPONSE_ACTION
        ):
            generation = open_trace.open_generation
            open_trace.open_generation = None
            if generation is None:
                generation = open_trace.root.start_child_generation(
                    GENERATE_ANSWER_NAME, None, {}
                )
            update_and_end_observation(
                generation,
                ObservationUpdate(
                    output=response.text,
                    metadata=build_model_response_metadata_payload(model_ref, response),
                    model=model_ref.model_name,
                    usage_details=build_usage_details(response.token_usage),
                ),
            )

    def _write_failure(self, open_trace: OpenTrace, error_code: ErrorCode) -> None:
        open_trace.failure_code = error_code
        with wrap_langfuse_errors(LangfuseFailureRecordError, RECORD_FAILURE_ACTION):
            open_trace.root.update_observation(
                ObservationUpdate(level="ERROR", status_message=error_code.value)
            )

    def _end_open_trace(self, open_trace: OpenTrace, meta: QueryMeta) -> None:
        with wrap_langfuse_errors(LangfuseTraceCloseError, CLOSE_REQUEST_TRACE_ACTION):
            meta_payload = build_query_meta_payload(meta)
            try:
                end_open_generation(open_trace)
            finally:
                update_and_end_observation(
                    open_trace.root,
                    ObservationUpdate(output=meta_payload, metadata=meta_payload),
                )


def update_and_end_observation(
    observation: TraceObservation, update: ObservationUpdate
) -> None:
    try:
        observation.update_observation(update)
    finally:
        observation.end_observation()


def end_open_generation(open_trace: OpenTrace) -> None:
    generation = open_trace.open_generation
    open_trace.open_generation = None
    if generation is None:
        return
    if open_trace.failure_code is None:
        update = ObservationUpdate()
    else:
        update = ObservationUpdate(
            level="ERROR", status_message=open_trace.failure_code.value
        )
    update_and_end_observation(generation, update)
