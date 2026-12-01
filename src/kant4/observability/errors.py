from collections.abc import Generator
from contextlib import contextmanager


class TraceRecordingError(Exception):
    def __init__(self, message: str = "") -> None:
        super().__init__(message)
        self.message = message


class LangfuseClientInitializationError(TraceRecordingError):
    pass


class LangfuseTraceOpenError(TraceRecordingError):
    pass


class LangfuseRetrievalRecordError(TraceRecordingError):
    pass


class LangfuseModelInputRecordError(TraceRecordingError):
    pass


class LangfuseModelResponseRecordError(TraceRecordingError):
    pass


class LangfuseFailureRecordError(TraceRecordingError):
    pass


class LangfuseTraceCloseError(TraceRecordingError):
    pass


class LangfuseFlushError(TraceRecordingError):
    pass


class TraceNotOpenError(TraceRecordingError):
    pass


@contextmanager
def wrap_langfuse_errors(
    error_type: type[TraceRecordingError], action_label: str
) -> Generator[None]:
    try:
        yield
    except TraceRecordingError:
        raise
    except Exception as error:
        raise error_type(
            f"{action_label} 중 Langfuse 호출이 실패했다. "
            "Langfuse 서버 주소 · 키 설정과 SDK 로그를 확인한다"
        ) from error
