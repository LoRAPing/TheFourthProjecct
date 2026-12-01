from kant4.shared_model.types import (
    ErrorCode,
    ModelInput,
    ModelRef,
    ModelResponse,
    QueryMeta,
    RetrievalRequest,
    RetrievalResult,
)


class NoopTraceRecorder:
    def open_request_trace(self, request_id: str, question: str) -> str | None:
        return None

    def record_retrieval(
        self,
        trace_id: str | None,
        request: RetrievalRequest,
        result: RetrievalResult,
    ) -> None:
        return None

    def record_model_input(self, trace_id: str | None, model_input: ModelInput) -> None:
        return None

    def record_model_response(
        self, trace_id: str | None, model_ref: ModelRef, response: ModelResponse
    ) -> None:
        return None

    def record_failure(self, trace_id: str | None, error_code: ErrorCode) -> None:
        return None

    def close_request_trace(self, trace_id: str | None, meta: QueryMeta) -> None:
        return None
