import logging
from collections.abc import Generator
from contextlib import contextmanager

from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from kant4.shared_model.errors import ContractError
from kant4.util import GuardOpenError

NO_KEY = "-"

logger = logging.getLogger(__name__)


class AnswerCacheError(ContractError):
    pass


class AnswerCacheConnectionError(AnswerCacheError):
    pass


class AnswerCacheReadError(AnswerCacheError):
    pass


class AnswerCacheWriteError(AnswerCacheError):
    pass


class AnswerCacheEntryInvalidError(AnswerCacheError):
    pass


class AnswerCacheCloseError(AnswerCacheError):
    pass


def select_error_type(
    error_type: type[AnswerCacheError], cause: BaseException
) -> type[AnswerCacheError]:
    if isinstance(
        cause, RedisConnectionError | RedisTimeoutError | TimeoutError | GuardOpenError
    ):
        return AnswerCacheConnectionError
    return error_type


def build_failure_message(action: str) -> str:
    return (
        f"{action} 중 Redis 호출이 실패했다. "
        "Redis 서버 상태와 REDIS_URL 설정을 확인한다"
    )


def log_answer_cache_failure(
    action: str, error: AnswerCacheError, key_digest: str | None, cause: BaseException
) -> None:
    log_level = logging.DEBUG if isinstance(cause, GuardOpenError) else logging.WARNING
    logger.log(
        log_level,
        "답변 캐시 실패 action=%s error=%s key=%s cause=%s",
        action,
        type(error).__name__,
        NO_KEY if key_digest is None else key_digest,
        type(cause).__name__,
    )


@contextmanager
def wrap_answer_cache_errors(
    error_type: type[AnswerCacheError], action: str, key_digest: str | None
) -> Generator[None]:
    try:
        yield
    except ContractError:
        raise
    except Exception as error:
        named_error = select_error_type(error_type, error)(
            build_failure_message(action)
        )
        log_answer_cache_failure(action, named_error, key_digest, error)
        raise named_error from error
