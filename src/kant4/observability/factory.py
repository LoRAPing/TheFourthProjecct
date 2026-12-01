import logging
import threading

from kant4.observability.errors import (
    LangfuseClientInitializationError,
    wrap_langfuse_errors,
)
from kant4.observability.langfuse_recorder import LangfuseTraceRecorder
from kant4.observability.noop import NoopTraceRecorder
from kant4.shared_model.interfaces import TraceRecorder
from kant4.util import ObservabilitySettings, Settings
from kant4.util.secret_masking import collect_secret_values

CREATE_CLIENT_ACTION = "create_langfuse_client"

logger = logging.getLogger(__name__)


class TraceRecorderCache:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._recorders: dict[ObservabilitySettings, TraceRecorder] = {}

    def find_or_build_recorder(self, settings: Settings) -> TraceRecorder:
        with self._lock:
            cached_recorder = self._recorders.get(settings.observability)
            if cached_recorder is not None:
                return cached_recorder
            try:
                recorder = build_langfuse_trace_recorder(settings)
            except LangfuseClientInitializationError as error:
                log_client_initialization_failure(error)
                return NoopTraceRecorder()
            self._recorders[settings.observability] = recorder
            return recorder

    def clear_recorders(self) -> None:
        with self._lock:
            self._recorders.clear()


TRACE_RECORDER_CACHE = TraceRecorderCache()


def build_langfuse_trace_recorder(settings: Settings) -> LangfuseTraceRecorder:
    with wrap_langfuse_errors(LangfuseClientInitializationError, CREATE_CLIENT_ACTION):
        from kant4.observability.langfuse_sdk import build_langfuse_trace_client

        client = build_langfuse_trace_client(
            settings.observability, collect_secret_values(settings)
        )
    return LangfuseTraceRecorder(client)


def log_client_initialization_failure(error: LangfuseClientInitializationError) -> None:
    logger.warning(
        "Langfuse 클라이언트를 만들지 못해 기록 없이 동작한다 action=%s error=%s",
        CREATE_CLIENT_ACTION,
        type(error).__name__,
        exc_info=error,
    )


def create_trace_recorder(settings: Settings) -> TraceRecorder:
    if not settings.observability.enabled:
        return NoopTraceRecorder()
    return TRACE_RECORDER_CACHE.find_or_build_recorder(settings)


def clear_trace_recorder_cache() -> None:
    TRACE_RECORDER_CACHE.clear_recorders()
