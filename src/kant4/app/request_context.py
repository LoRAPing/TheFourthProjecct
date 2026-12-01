import uuid

from kant4.shared_model.interfaces import TraceRecorder
from kant4.shared_model.types import RequestContext


def generate_request_id() -> str:
    return uuid.uuid4().hex


class RequestContextFactory:
    def __init__(self, trace_recorder: TraceRecorder) -> None:
        self._trace_recorder = trace_recorder

    def open_request_context(self, question: str) -> RequestContext:
        request_id = generate_request_id()
        trace_id = self._trace_recorder.open_request_trace(request_id, question)
        return RequestContext(request_id=request_id, trace_id=trace_id)
