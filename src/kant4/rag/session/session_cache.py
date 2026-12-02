import re
from typing import Protocol, runtime_checkable

from redis import Redis

from kant4.rag.session.errors import (
    SessionCacheCloseError,
    SessionCacheFillError,
    SessionCacheInvalidationError,
    SessionCacheReadError,
    wrap_session_cache_errors,
)
from kant4.shared_model.types import SESSION_ID_PATTERN, SessionInfo
from kant4.util import GuardedCaller

SESSION_KEY_PREFIX = "kant4:session:"
SESSION_CACHE_TURN_LIMIT = 100
FIND_ACTION = "find_cached_session"
FILL_ACTION = "fill_cached_session"
INVALIDATE_ACTION = "invalidate_cached_session"
CLOSE_ACTION = "close_session_cache_client"
SESSION_ID_FORMAT = re.compile(SESSION_ID_PATTERN)


@runtime_checkable
class SessionCache(Protocol):
    def find_session(self, session_id: str) -> SessionInfo | None: ...

    def fill_session(self, session_id: str, session_info: SessionInfo) -> None: ...

    def invalidate_session(self, session_id: str) -> None: ...


def is_cacheable_session_id(session_id: str) -> bool:
    return SESSION_ID_FORMAT.fullmatch(session_id) is not None


def build_session_cache_key(session_id: str) -> str:
    return f"{SESSION_KEY_PREFIX}{session_id}"


class RedisSessionCache:
    def __init__(
        self, client: Redis, ttl_seconds: int, guarded_caller: GuardedCaller
    ) -> None:
        self._client = client
        self._ttl_seconds = ttl_seconds
        self._guarded_caller = guarded_caller

    def close(self) -> None:
        try:
            with wrap_session_cache_errors(SessionCacheCloseError, CLOSE_ACTION, None):
                self._client.close()
        finally:
            self._guarded_caller.close()

    def find_session(self, session_id: str) -> SessionInfo | None:
        with wrap_session_cache_errors(SessionCacheReadError, FIND_ACTION, session_id):
            raw_entry = self._guarded_caller.call(
                lambda: self._client.get(build_session_cache_key(session_id))
            )
            if raw_entry is None:
                return None
            return SessionInfo.model_validate_json(raw_entry)

    def fill_session(self, session_id: str, session_info: SessionInfo) -> None:
        with wrap_session_cache_errors(SessionCacheFillError, FILL_ACTION, session_id):
            self._guarded_caller.call(
                lambda: self._client.set(
                    build_session_cache_key(session_id),
                    session_info.model_dump_json(),
                    ex=self._ttl_seconds,
                )
            )

    def invalidate_session(self, session_id: str) -> None:
        with wrap_session_cache_errors(
            SessionCacheInvalidationError, INVALIDATE_ACTION, session_id
        ):
            self._guarded_caller.call(
                lambda: self._client.delete(build_session_cache_key(session_id))
            )
