from kant4.observability.noop import NoopTraceRecorder
from kant4.shared_model.interfaces import TraceRecorder
from kant4.util import Settings


def create_trace_recorder(settings: Settings) -> TraceRecorder:
    return NoopTraceRecorder()
