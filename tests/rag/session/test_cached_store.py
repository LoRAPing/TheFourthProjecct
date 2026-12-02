import logging

import pytest
from redis.exceptions import RedisError

from kant4.rag.session import (
    SESSION_CACHE_TURN_LIMIT,
    CachedSessionStore,
    PostgresSessionStore,
    SessionCache,
    SessionHistoryReadError,
    SessionIdInvalidError,
    SessionRecorder,
    SessionTurnAppendError,
)
from kant4.rag.session.sql_statements import (
    SELECT_SESSION_WITH_LATEST_TURNS,
    UPSERT_SESSION_AND_COUNT_TURN,
)
from kant4.shared_model.interfaces import SessionService
from kant4.shared_model.types import SessionInfo, SessionTurn
from tests.rag.cache.builders import (
    GUARD_COOLDOWN_SECONDS,
    AdjustableClock,
    inspect_keys,
)
from tests.rag.session.builders import (
    LEAKED_CREDENTIAL,
    LEAKED_DATABASE_URL,
    SESSION_ID,
    TURN_ANSWER,
    TURN_QUESTION,
    build_turn,
)
from tests.rag.session.cache_builders import (
    DEFAULT_LIMIT,
    LEAKED_REDIS_CREDENTIAL,
    LEAKED_REDIS_URL,
    SESSION_CACHE_TTL_SECONDS,
    SESSION_KEY,
    CachedStoreHarness,
    build_cached_store_harness,
)
from tests.rag.session.fakes import FakeSessionDatabase

THREE_TURNS = 3
TWO_TURNS = 2
OTHER_SESSION_ID = "session-0002"


def raise_redis_error(*arguments: object, **options: object) -> None:
    raise RedisError(f"cannot reach {LEAKED_REDIS_URL}")


def make_session_upsert_fail(database: FakeSessionDatabase) -> None:
    database.failures[UPSERT_SESSION_AND_COUNT_TURN] = ConnectionError("upsert failed")


def make_history_select_fail(database: FakeSessionDatabase) -> None:
    database.failures[SELECT_SESSION_WITH_LATEST_TURNS] = ConnectionError(
        "select failed"
    )


def write_turns(harness: CachedStoreHarness, count: int) -> None:
    for number in range(1, count + 1):
        harness.cached_store.append_turn(SESSION_ID, build_turn(number))


async def read_session(
    harness: CachedStoreHarness, limit: int = DEFAULT_LIMIT
) -> SessionInfo:
    session_info = await harness.cached_store.get_session(SESSION_ID, limit)
    assert session_info is not None
    return session_info


def test_cached_store_conforms_to_both_session_protocols() -> None:
    harness = build_cached_store_harness()
    assert isinstance(harness.cached_store, SessionRecorder)
    assert isinstance(harness.cached_store, SessionService)
    assert isinstance(harness.redis_cache, SessionCache)


async def test_miss_reads_the_database_and_fills_the_cache_with_a_ttl() -> None:
    harness = build_cached_store_harness()
    write_turns(harness, TWO_TURNS)
    session_info = await read_session(harness)
    assert session_info.turn_count == TWO_TURNS
    assert harness.client.exists(SESSION_KEY) == 1
    assert 0 < harness.client.ttl(SESSION_KEY) <= SESSION_CACHE_TTL_SECONDS


async def test_hit_does_not_touch_the_database() -> None:
    harness = build_cached_store_harness()
    write_turns(harness, TWO_TURNS)
    first_info = await read_session(harness)
    harness.database.statements.clear()
    connection_count = harness.database.connection_count
    second_info = await read_session(harness)
    assert second_info == first_info
    assert harness.database.statements == []
    assert harness.database.connection_count == connection_count


async def test_append_invalidates_and_the_next_read_fills_again() -> None:
    harness = build_cached_store_harness()
    write_turns(harness, 1)
    await read_session(harness)
    assert harness.client.exists(SESSION_KEY) == 1
    harness.cached_store.append_turn(SESSION_ID, build_turn(TWO_TURNS))
    assert harness.client.exists(SESSION_KEY) == 0
    refreshed_info = await read_session(harness)
    assert refreshed_info.turn_count == TWO_TURNS
    assert harness.client.exists(SESSION_KEY) == 1


async def test_failed_database_write_leaves_the_cache_untouched() -> None:
    harness = build_cached_store_harness()
    write_turns(harness, 1)
    cached_info = await read_session(harness)
    make_session_upsert_fail(harness.database)
    with pytest.raises(SessionTurnAppendError):
        harness.cached_store.append_turn(SESSION_ID, build_turn(TWO_TURNS))
    assert harness.client.exists(SESSION_KEY) == 1
    assert await read_session(harness) == cached_info


async def test_failed_database_write_does_not_create_a_cache_entry() -> None:
    harness = build_cached_store_harness()
    make_session_upsert_fail(harness.database)
    with pytest.raises(SessionTurnAppendError):
        harness.cached_store.append_turn(SESSION_ID, build_turn(1))
    assert inspect_keys(harness.client).dbsize() == 0


async def test_limit_is_applied_when_reading_and_the_count_stays_whole() -> None:
    harness = build_cached_store_harness()
    write_turns(harness, THREE_TURNS)
    await read_session(harness)
    limited_info = await read_session(harness, limit=TWO_TURNS)
    assert limited_info.turn_count == THREE_TURNS
    assert [turn.request_id for turn in limited_info.turns] == [
        "request-2",
        "request-3",
    ]
    assert len((await read_session(harness, limit=1)).turns) == 1


async def test_limit_gives_the_same_result_on_a_miss_and_on_a_hit() -> None:
    harness = build_cached_store_harness()
    write_turns(harness, THREE_TURNS)
    miss_info = await read_session(harness, limit=TWO_TURNS)
    hit_info = await read_session(harness, limit=TWO_TURNS)
    assert miss_info == hit_info
    assert len(miss_info.turns) == TWO_TURNS


async def test_cache_holds_the_latest_hundred_turns_with_the_full_count() -> None:
    harness = build_cached_store_harness()
    turn_total = SESSION_CACHE_TURN_LIMIT + TWO_TURNS
    write_turns(harness, turn_total)
    await read_session(harness)
    cached_info = harness.redis_cache.find_session(SESSION_ID)
    assert cached_info is not None
    assert cached_info.turn_count == turn_total
    assert len(cached_info.turns) == SESSION_CACHE_TURN_LIMIT
    assert cached_info.turns[-1].request_id == f"request-{turn_total}"


async def test_limit_above_the_cached_turns_reads_the_database_directly() -> None:
    harness = build_cached_store_harness()
    write_turns(harness, 1)
    session_info = await harness.cached_store.get_session(
        SESSION_ID, SESSION_CACHE_TURN_LIMIT + 1
    )
    assert session_info is not None
    assert inspect_keys(harness.client).dbsize() == 0


async def test_missing_session_is_none_and_is_not_cached() -> None:
    harness = build_cached_store_harness()
    assert (
        await harness.cached_store.get_session(OTHER_SESSION_ID, DEFAULT_LIMIT) is None
    )
    assert inspect_keys(harness.client).dbsize() == 0


async def test_cached_session_is_still_readable_while_the_database_is_down() -> None:
    harness = build_cached_store_harness()
    write_turns(harness, 1)
    cached_info = await read_session(harness)
    harness.database.connection_failure = ConnectionError("database is down")
    assert await read_session(harness) == cached_info


async def test_uncached_session_fails_while_the_database_is_down() -> None:
    harness = build_cached_store_harness()
    write_turns(harness, 1)
    harness.database.connection_failure = ConnectionError("database is down")
    with pytest.raises(SessionHistoryReadError):
        await read_session(harness)


async def test_database_read_failure_is_not_mixed_up_with_a_missing_session() -> None:
    harness = build_cached_store_harness()
    write_turns(harness, 1)
    make_history_select_fail(harness.database)
    with pytest.raises(SessionHistoryReadError):
        await harness.cached_store.get_session(SESSION_ID, DEFAULT_LIMIT)


async def test_invalid_session_id_goes_to_the_database_store_which_rejects_it() -> None:
    harness = build_cached_store_harness()
    with pytest.raises(SessionIdInvalidError):
        await harness.cached_store.get_session("short", DEFAULT_LIMIT)
    with pytest.raises(SessionIdInvalidError):
        harness.cached_store.append_turn("short", build_turn(1))
    assert inspect_keys(harness.client).dbsize() == 0


async def test_read_failure_falls_back_to_the_database_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    harness = build_cached_store_harness()
    write_turns(harness, 1)
    harness.server.connected = False
    caplog.set_level(logging.WARNING)
    session_info = await read_session(harness)
    assert session_info.turn_count == 1
    assert "action=find_cached_session" in caplog.text
    assert "error=SessionCacheConnectionError" in caplog.text
    assert "action=fill_cached_session" not in caplog.text


async def test_fill_failure_still_returns_the_database_result(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    harness = build_cached_store_harness()
    write_turns(harness, 1)
    monkeypatch.setattr(harness.client, "set", raise_redis_error)
    caplog.set_level(logging.WARNING)
    session_info = await read_session(harness)
    assert session_info.turn_count == 1
    assert "action=fill_cached_session" in caplog.text
    assert "error=SessionCacheFillError" in caplog.text


async def test_invalidation_failure_does_not_fail_the_database_write(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    harness = build_cached_store_harness()
    monkeypatch.setattr(harness.client, "delete", raise_redis_error)
    caplog.set_level(logging.WARNING)
    harness.cached_store.append_turn(SESSION_ID, build_turn(1))
    assert harness.database.sessions[SESSION_ID].turn_count == 1
    assert "action=invalidate_cached_session" in caplog.text
    assert "error=SessionCacheInvalidationError" in caplog.text


async def test_redis_outage_keeps_both_paths_working_and_logs_no_secret_or_body(
    caplog: pytest.LogCaptureFixture,
) -> None:
    harness = build_cached_store_harness()
    harness.server.connected = False
    caplog.set_level(logging.DEBUG)
    harness.cached_store.append_turn(SESSION_ID, build_turn(1, TURN_QUESTION))
    session_info = await read_session(harness)
    assert session_info.turns[0].question == TURN_QUESTION
    for leaked_text in (
        TURN_QUESTION,
        TURN_ANSWER,
        LEAKED_REDIS_URL,
        LEAKED_REDIS_CREDENTIAL,
        LEAKED_DATABASE_URL,
        LEAKED_CREDENTIAL,
        SESSION_ID,
    ):
        assert leaked_text not in caplog.text


async def test_cache_works_again_once_redis_is_back() -> None:
    clock = AdjustableClock()
    harness = build_cached_store_harness(clock.read_time)
    write_turns(harness, 1)
    harness.server.connected = False
    await read_session(harness)
    harness.server.connected = True
    clock.advance(GUARD_COOLDOWN_SECONDS)
    await read_session(harness)
    assert harness.client.exists(SESSION_KEY) == 1
    harness.database.statements.clear()
    await read_session(harness)
    assert harness.database.statements == []


async def test_broken_cached_entry_is_replaced_from_the_database() -> None:
    harness = build_cached_store_harness()
    write_turns(harness, 1)
    harness.client.set(SESSION_KEY, "{not json")
    session_info = await read_session(harness)
    assert session_info.turn_count == 1
    repaired_info = harness.redis_cache.find_session(SESSION_ID)
    assert repaired_info == session_info


class AppendingAfterReadStore:
    def __init__(self, session_store: PostgresSessionStore) -> None:
        self.session_store = session_store
        self.cached_store: CachedSessionStore | None = None

    def append_turn(self, session_id: str, turn: SessionTurn) -> None:
        self.session_store.append_turn(session_id, turn)

    async def get_session(self, session_id: str, limit: int) -> SessionInfo | None:
        stale_info = await self.session_store.get_session(session_id, limit)
        if self.cached_store is not None:
            self.cached_store.append_turn(session_id, build_turn(TWO_TURNS))
            self.cached_store = None
        return stale_info


async def test_append_during_database_read_prevents_filling_the_stale_value() -> None:
    harness = build_cached_store_harness()
    write_turns(harness, 1)
    appending_store = AppendingAfterReadStore(harness.postgres_store)
    cached_store = CachedSessionStore(appending_store, harness.redis_cache)
    appending_store.cached_store = cached_store
    stale_info = await cached_store.get_session(SESSION_ID, DEFAULT_LIMIT)
    assert stale_info is not None
    assert stale_info.turn_count == 1
    assert harness.client.exists(SESSION_KEY) == 0
    assert (await read_session(harness)).turn_count == TWO_TURNS
