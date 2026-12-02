import logging

from kant4.observability.errors import (
    LangfuseClientInitializationError,
    wrap_langfuse_errors,
)
from kant4.observability.langfuse_recorder import LangfuseTraceRecorder
from kant4.observability.noop import NoopTraceRecorder
from kant4.shared_model.interfaces import TraceRecorder
from kant4.util import InstanceCache, ObservabilitySettings, Settings
from kant4.util.secret_masking import collect_secret_values

CREATE_CLIENT_ACTION = "create_langfuse_client"

logger = logging.getLogger(__name__)


TRACE_RECORDER_CACHE: InstanceCache[ObservabilitySettings, TraceRecorder] = (
    InstanceCache()
)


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
    try:
        return TRACE_RECORDER_CACHE.find_or_build_instance(
            settings.observability, lambda: build_langfuse_trace_recorder(settings)
        )
    except LangfuseClientInitializationError as error:
        log_client_initialization_failure(error)
        return NoopTraceRecorder()


def flush_trace_recorder(settings: Settings) -> None:
    recorder = TRACE_RECORDER_CACHE.find_instance(settings.observability)
    if isinstance(recorder, LangfuseTraceRecorder):
        recorder.flush_traces()


def clear_trace_recorder_cache() -> None:
    TRACE_RECORDER_CACHE.clear_instances()
