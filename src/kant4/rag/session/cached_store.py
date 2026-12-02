import asyncio
import threading

from kant4.rag.session.errors import SessionCacheError
from kant4.rag.session.session_cache import (
    SESSION_CACHE_TURN_LIMIT,
    SessionCache,
    is_cacheable_session_id,
)
from kant4.rag.session.store import SessionStore
from kant4.shared_model.types import SessionInfo, SessionTurn
from kant4.util import close_every_resource


def slice_latest_turns(session_info: SessionInfo, limit: int) -> SessionInfo:
    latest_turns = session_info.turns[-limit:] if limit > 0 else []
    return session_info.model_copy(update={"turns": latest_turns})


class AppendCounter:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._count = 0

    def read_count(self) -> int:
        with self._lock:
            return self._count

    def increase_count(self) -> None:
        with self._lock:
            self._count += 1


class CachedSessionStore:
    def __init__(
        self, session_store: SessionStore, session_cache: SessionCache
    ) -> None:
        self._session_store = session_store
        self._session_cache = session_cache
        self._append_counter = AppendCounter()

    def close(self) -> None:
        close_every_resource([self._session_store, self._session_cache])

    def append_turn(self, session_id: str, turn: SessionTurn) -> None:
        self._session_store.append_turn(session_id, turn)
        self._append_counter.increase_count()
        if is_cacheable_session_id(session_id):
            self._invalidate_cached_session(session_id)

    async def get_session(self, session_id: str, limit: int) -> SessionInfo | None:
        if not is_cacheable_session_id(session_id) or limit > SESSION_CACHE_TURN_LIMIT:
            return await self._session_store.get_session(session_id, limit)
        cached_session = await asyncio.to_thread(self._find_cached_session, session_id)
        if cached_session is not None:
            return slice_latest_turns(cached_session, limit)
        appended_count = self._append_counter.read_count()
        stored_session = await self._session_store.get_session(
            session_id, SESSION_CACHE_TURN_LIMIT
        )
        if stored_session is None:
            return None
        if appended_count == self._append_counter.read_count():
            await asyncio.to_thread(
                self._fill_cached_session, session_id, stored_session
            )
        return slice_latest_turns(stored_session, limit)

    def _find_cached_session(self, session_id: str) -> SessionInfo | None:
        try:
            return self._session_cache.find_session(session_id)
        except SessionCacheError:
            return None

    def _fill_cached_session(self, session_id: str, session_info: SessionInfo) -> None:
        try:
            self._session_cache.fill_session(session_id, session_info)
        except SessionCacheError:
            return

    def _invalidate_cached_session(self, session_id: str) -> None:
        try:
            self._session_cache.invalidate_session(session_id)
        except SessionCacheError:
            return
