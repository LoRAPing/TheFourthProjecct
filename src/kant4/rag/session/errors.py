import logging
from collections.abc import Generator
from contextlib import contextmanager

import psycopg
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from kant4.shared_model.errors import ContractError, InvalidInputError
from kant4.util import GuardOpenError

SESSION_ID_PREFIX_LENGTH = 8
NO_SESSION_ID = "-"
NO_CAUSE = "none"

logger = logging.getLogger(__name__)


class SessionStoreError(ContractError):
    pass


class SessionDatabaseConnectionError(SessionStoreError):
    pass


class SessionSchemaCreationError(SessionStoreError):
    pass


class SessionTurnAppendError(SessionStoreError):
    pass


class SessionHistoryReadError(SessionStoreError):
    pass


class SessionTurnPayloadError(SessionStoreError):
    pass


class SessionIdInvalidError(InvalidInputError):
    pass


class SessionDatabasePoolCloseError(SessionStoreError):
    pass


class SessionCacheError(SessionStoreError):
    pass


class SessionCacheConnectionError(SessionCacheError):
    pass


class SessionCacheReadError(SessionCacheError):
    pass


class SessionCacheFillError(SessionCacheError):
    pass


class SessionCacheInvalidationError(SessionCacheError):
    pass


class SessionCacheCloseError(SessionCacheError):
    pass


def abbreviate_session_id(session_id: str | None) -> str:
    if session_id is None:
        return NO_SESSION_ID
    return session_id[:SESSION_ID_PREFIX_LENGTH]


def describe_cause(cause: BaseException | None) -> str:
    if cause is None:
        return NO_CAUSE
    if isinstance(cause, psycopg.Error) and cause.sqlstate is not None:
        return f"{type(cause).__name__}(sqlstate={cause.sqlstate})"
    return type(cause).__name__


def log_session_failure(
    action: str,
    error: ContractError,
    session_id: str | None,
    cause: BaseException | None,
) -> None:
    log_level = logging.DEBUG if isinstance(cause, GuardOpenError) else logging.WARNING
    logger.log(
        log_level,
        "세션 저장소 실패 action=%s error=%s session=%s cause=%s",
        action,
        type(error).__name__,
        abbreviate_session_id(session_id),
        describe_cause(cause),
    )


def build_failure_message(action: str) -> str:
    return (
        f"{action} 중 PostgreSQL 호출이 실패했다. "
        "PostgreSQL 서버 상태와 DATABASE_URL 설정을 확인한다"
    )


def build_logged_error(
    error_type: type[ContractError],
    action: str,
    session_id: str | None,
    message: str,
) -> ContractError:
    error = error_type(message)
    log_session_failure(action, error, session_id, None)
    return error


@contextmanager
def wrap_session_errors(
    error_type: type[ContractError], action: str, session_id: str | None
) -> Generator[None]:
    try:
        yield
    except ContractError:
        raise
    except Exception as error:
        named_error = error_type(build_failure_message(action))
        log_session_failure(action, named_error, session_id, error)
        raise named_error from error


def select_cache_error_type(
    error_type: type[SessionCacheError], cause: BaseException
) -> type[SessionCacheError]:
    if isinstance(
        cause, RedisConnectionError | RedisTimeoutError | TimeoutError | GuardOpenError
    ):
        return SessionCacheConnectionError
    return error_type


def build_cache_failure_message(action: str) -> str:
    return (
        f"{action} 중 Redis 호출이 실패했다. "
        "Redis 서버 상태와 REDIS_URL 설정을 확인한다"
    )


@contextmanager
def wrap_session_cache_errors(
    error_type: type[SessionCacheError], action: str, session_id: str | None
) -> Generator[None]:
    try:
        yield
    except ContractError:
        raise
    except Exception as error:
        named_error = select_cache_error_type(error_type, error)(
            build_cache_failure_message(action)
        )
        log_session_failure(action, named_error, session_id, error)
        raise named_error from error
