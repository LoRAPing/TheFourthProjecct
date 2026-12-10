from redis import Redis
from redis.backoff import NoBackoff
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError
from redis.retry import Retry

from kant4.rag.session.errors import (
    SessionCacheConnectionError,
    wrap_session_cache_errors,
)

CREATE_CLIENT_ACTION = "create_session_cache_client"
NO_RETRIES = 0
OUTAGE_ERRORS = (RedisConnectionError, RedisTimeoutError)


def create_session_redis_client(redis_url: str, timeout_seconds: float) -> Redis:
    with wrap_session_cache_errors(
        SessionCacheConnectionError, CREATE_CLIENT_ACTION, None
    ):
        return Redis.from_url(
            redis_url,
            socket_timeout=timeout_seconds,
            socket_connect_timeout=timeout_seconds,
            decode_responses=True,
            retry=Retry(NoBackoff(), NO_RETRIES),
        )
