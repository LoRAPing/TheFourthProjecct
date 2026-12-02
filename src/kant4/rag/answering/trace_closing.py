import logging

from kant4.shared_model.interfaces import TraceRecorder
from kant4.shared_model.types import QueryMeta

CLOSE_REQUEST_TRACE_ACTION = "close_request_trace"

logger = logging.getLogger(__name__)


def close_request_trace_without_raising(
    trace_recorder: TraceRecorder, trace_id: str | None, meta: QueryMeta
) -> None:
    try:
        trace_recorder.close_request_trace(trace_id, meta)
    except Exception as error:
        logger.exception(
            "trace 닫기 실패 action=%s error=%s trace_id=%s",
            CLOSE_REQUEST_TRACE_ACTION,
            type(error).__name__,
            trace_id,
        )
