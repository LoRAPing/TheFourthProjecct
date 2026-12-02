import logging
from collections.abc import Generator
from contextlib import contextmanager

from kant4.shared_model.errors import (
    ContractError,
    IndexNotReadyError,
    IngestError,
    RetrievalError,
)
from kant4.util import mask_secret_values

NO_INDEX_NAME = "-"
CAUSE_MESSAGE_LIMIT = 200

logger = logging.getLogger(__name__)


class QdrantClientCreationError(IndexNotReadyError):
    pass


class QdrantIndexDeleteError(IngestError):
    pass


class QdrantChunkWriteError(IngestError):
    pass


class QdrantIndexAliasSwitchError(IngestError):
    pass


class QdrantCollectionCleanupError(IngestError):
    pass


class QdrantClientCloseError(IndexNotReadyError):
    pass


class QdrantManifestWriteError(IngestError):
    pass


class QdrantManifestReadError(IndexNotReadyError):
    pass


class QdrantManifestPayloadError(IndexNotReadyError):
    pass


class QdrantIndexCollectionMissingError(IndexNotReadyError):
    pass


class QdrantVectorSearchError(RetrievalError):
    pass


class QdrantKeywordIndexLoadError(RetrievalError):
    pass


class QdrantChunkPayloadError(RetrievalError):
    pass


def describe_cause(cause: BaseException | None) -> str:
    if cause is None:
        return "none"
    masked_message = mask_secret_values(str(cause))
    cause_message = " ".join(masked_message.split())[:CAUSE_MESSAGE_LIMIT]
    return f"{type(cause).__name__}: {cause_message}"


def log_qdrant_failure(
    action: str,
    error: ContractError,
    index_name: str | None,
    cause: BaseException | None,
) -> None:
    logger.warning(
        "Qdrant 색인 저장소 실패 action=%s error=%s index=%s cause=%s",
        action,
        type(error).__name__,
        NO_INDEX_NAME if index_name is None else index_name,
        describe_cause(cause),
    )


def build_failure_message(action: str, index_name: str | None) -> str:
    target = "" if index_name is None else f" (index={index_name})"
    return (
        f"{action} 중 Qdrant 호출이 실패했다{target}. "
        "Qdrant 서버 상태와 QDRANT_URL 설정을 확인한다"
    )


def build_logged_error(
    error_type: type[ContractError], action: str, index_name: str, message: str
) -> ContractError:
    error = error_type(message)
    log_qdrant_failure(action, error, index_name, None)
    return error


@contextmanager
def wrap_qdrant_errors(
    error_type: type[ContractError], action: str, index_name: str | None
) -> Generator[None]:
    try:
        yield
    except ContractError:
        raise
    except Exception as error:
        named_error = error_type(build_failure_message(action, index_name))
        log_qdrant_failure(action, named_error, index_name, error)
        raise named_error from error
