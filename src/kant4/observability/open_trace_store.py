import threading
from dataclasses import dataclass

from kant4.observability.errors import TraceNotOpenError
from kant4.observability.trace_client import TraceObservation
from kant4.shared_model.types import ErrorCode


@dataclass
class OpenTrace:
    request_id: str
    root: TraceObservation
    open_generation: TraceObservation | None = None
    failure_code: ErrorCode | None = None


class OpenTraceStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._open_traces: dict[str, OpenTrace] = {}

    def add_open_trace(self, trace_id: str, open_trace: OpenTrace) -> None:
        with self._lock:
            self._open_traces[trace_id] = open_trace

    def find_open_trace(self, trace_id: str) -> OpenTrace:
        with self._lock:
            open_trace = self._open_traces.get(trace_id)
        if open_trace is None:
            raise build_trace_not_open_error(trace_id)
        return open_trace

    def remove_open_trace(self, trace_id: str) -> OpenTrace:
        with self._lock:
            open_trace = self._open_traces.pop(trace_id, None)
        if open_trace is None:
            raise build_trace_not_open_error(trace_id)
        return open_trace

    def count_open_traces(self) -> int:
        with self._lock:
            return len(self._open_traces)


def build_trace_not_open_error(trace_id: str) -> TraceNotOpenError:
    return TraceNotOpenError(
        f"열려 있지 않거나 이미 닫힌 trace 다: trace_id={trace_id}. "
        "open_request_trace 호출 여부와 close_request_trace 중복 호출을 확인한다"
    )
