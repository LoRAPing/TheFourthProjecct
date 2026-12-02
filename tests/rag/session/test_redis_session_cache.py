import logging
from collections.abc import Callable
from dataclasses import dataclass

import pytest
from fakeredis import FakeRedis, FakeServer
from redis.exceptions import RedisError
from redis.exceptions import TimeoutError as RedisTimeoutError

from kant4.rag.session import (
    RedisSessionCache,
    SessionCacheConnectionError,
    SessionCacheError,
    SessionCacheFillError,
    SessionCacheInvalidationError,
    SessionCacheReadError,
)
from kant4.rag.session.redis_client import create_session_redis_client
from kant4.rag.session.session_cache import is_cacheable_session_id
from kant4.shared_model.errors import ContractError
from kant4.shared_model.types import SessionInfo
from tests.rag.cache.builders import build_guarded_caller
from tests.rag.session.builders import (
    FIRST_ASKED_AT,
    SESSION_ID,
    TURN_ANSWER,
    TURN_QUESTION,
    build_turn,
)
from tests.rag.session.cache_builders import (
    LEAKED_REDIS_CREDENTIAL,
    LEAKED_REDIS_URL,
    SESSION_CACHE_TTL_SECONDS,
    SESSION_KEY,
)

SESSION_ID_PREFIX = SESSION_ID[:8]
FAILURE_MESSAGE = f"cannot reach {LEAKED_REDIS_URL}"
BROKEN_REDIS_URL = f"redis://default:{LEAKED_REDIS_CREDENTIAL}@redis:not-a-port/0"
CLIENT_TIMEOUT_SECONDS = 0.5


def raise_redis_error(*arguments: object, **options: object) -> None:
    raise RedisError(FAILURE_MESSAGE)


def raise_redis_timeout(*arguments: object, **options: object) -> None:
    raise RedisTimeoutError(FAILURE_MESSAGE)


def build_session_info() -> SessionInfo:
    return SessionInfo(
        session_id=SESSION_ID,
        created_at=FIRST_ASKED_AT,
        last_active_at=FIRST_ASKED_AT,
        turn_count=1,
        turns=[build_turn(1)],
    )


def build_redis_session_cache() -> tuple[RedisSessionCache, FakeRedis, FakeServer]:
    server = FakeServer()
    client = FakeRedis(server=server, decode_responses=True)
    return (
        RedisSessionCache(client, SESSION_CACHE_TTL_SECONDS, build_guarded_caller()),
        client,
        server,
    )


@dataclass(frozen=True)
class ErrorPathCase:
    label: str
    prepare: Callable[[FakeRedis, FakeServer, pytest.MonkeyPatch], None]
    operation: Callable[[RedisSessionCache], object]
    error_type: type[SessionCacheError]
    action: str


def fail_get(
    client: FakeRedis, server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client, "get", raise_redis_error)


def time_out_get(
    client: FakeRedis, server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client, "get", raise_redis_timeout)


def fail_set(
    client: FakeRedis, server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client, "set", raise_redis_error)


def fail_delete(
    client: FakeRedis, server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client, "delete", raise_redis_error)


def disconnect(
    client: FakeRedis, server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.connected = False


def store_broken_entry(
    client: FakeRedis, server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    client.set(SESSION_KEY, f"{{not json {TURN_QUESTION}")


def find_session(cache: RedisSessionCache) -> object:
    return cache.find_session(SESSION_ID)


def fill_session(cache: RedisSessionCache) -> None:
    cache.fill_session(SESSION_ID, build_session_info())


def invalidate_session(cache: RedisSessionCache) -> None:
    cache.invalidate_session(SESSION_ID)


ERROR_PATH_CASES = [
    ErrorPathCase(
        "read", fail_get, find_session, SessionCacheReadError, "find_cached_session"
    ),
    ErrorPathCase(
        "read_timeout",
        time_out_get,
        find_session,
        SessionCacheConnectionError,
        "find_cached_session",
    ),
    ErrorPathCase(
        "read_disconnected",
        disconnect,
        find_session,
        SessionCacheConnectionError,
        "find_cached_session",
    ),
    ErrorPathCase(
        "read_broken_entry",
        store_broken_entry,
        find_session,
        SessionCacheReadError,
        "find_cached_session",
    ),
    ErrorPathCase(
        "fill", fail_set, fill_session, SessionCacheFillError, "fill_cached_session"
    ),
    ErrorPathCase(
        "fill_disconnected",
        disconnect,
        fill_session,
        SessionCacheConnectionError,
        "fill_cached_session",
    ),
    ErrorPathCase(
        "invalidate",
        fail_delete,
        invalidate_session,
        SessionCacheInvalidationError,
        "invalidate_cached_session",
    ),
    ErrorPathCase(
        "invalidate_disconnected",
        disconnect,
        invalidate_session,
        SessionCacheConnectionError,
        "invalidate_cached_session",
    ),
]


def run_failing_operation(
    case: ErrorPathCase, monkeypatch: pytest.MonkeyPatch
) -> SessionCacheError:
    cache, client, server = build_redis_session_cache()
    case.prepare(client, server, monkeypatch)
    with pytest.raises(case.error_type) as raised:
        case.operation(cache)
    return raised.value


def test_filled_session_is_read_back_unchanged_with_a_ttl() -> None:
    cache, client, _ = build_redis_session_cache()
    cache.fill_session(SESSION_ID, build_session_info())
    assert cache.find_session(SESSION_ID) == build_session_info()
    assert 0 < client.ttl(SESSION_KEY) <= SESSION_CACHE_TTL_SECONDS


def test_unknown_session_is_a_miss() -> None:
    cache, _, _ = build_redis_session_cache()
    assert cache.find_session(SESSION_ID) is None


def test_invalidation_removes_the_key_and_ignores_a_missing_one() -> None:
    cache, client, _ = build_redis_session_cache()
    cache.invalidate_session(SESSION_ID)
    cache.fill_session(SESSION_ID, build_session_info())
    cache.invalidate_session(SESSION_ID)
    assert client.exists(SESSION_KEY) == 0


def test_key_is_the_prefix_and_the_session_id() -> None:
    assert SESSION_KEY == f"kant4:session:{SESSION_ID}"


@pytest.mark.parametrize(
    ("session_id", "cacheable"),
    [
        (SESSION_ID, True),
        ("short", False),
        ("session-0001:other", False),
        ("session-0001\n*", False),
        ("a" * 129, False),
    ],
)
def test_only_ids_that_match_the_session_pattern_are_cacheable(
    session_id: str, cacheable: bool
) -> None:
    assert is_cacheable_session_id(session_id) is cacheable


@pytest.mark.parametrize("case", ERROR_PATH_CASES, ids=lambda case: case.label)
def test_failure_becomes_the_named_error_with_the_library_error_as_cause(
    case: ErrorPathCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = run_failing_operation(case, monkeypatch)
    assert type(error) is case.error_type
    assert isinstance(error, ContractError)
    assert isinstance(error.__cause__, Exception)


@pytest.mark.parametrize("case", ERROR_PATH_CASES, ids=lambda case: case.label)
def test_failure_logs_one_warning_with_action_error_class_and_short_session(
    case: ErrorPathCase,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    error = run_failing_operation(case, monkeypatch)
    [record] = [
        record for record in caplog.records if record.levelno == logging.WARNING
    ]
    message = record.getMessage()
    assert f"action={case.action}" in message
    assert f"error={type(error).__name__}" in message
    assert f"session={SESSION_ID_PREFIX} " in message


@pytest.mark.parametrize("case", ERROR_PATH_CASES, ids=lambda case: case.label)
def test_failure_log_and_message_hold_no_body_url_credential_or_full_session_id(
    case: ErrorPathCase,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    error = run_failing_operation(case, monkeypatch)
    for leaked_text in (
        TURN_QUESTION,
        TURN_ANSWER,
        LEAKED_REDIS_URL,
        LEAKED_REDIS_CREDENTIAL,
        SESSION_ID,
    ):
        assert leaked_text not in caplog.text
        assert leaked_text not in str(error)
    assert all(record.exc_info is None for record in caplog.records)


def test_unusable_address_becomes_the_connection_error_without_the_address(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    with pytest.raises(SessionCacheConnectionError) as raised:
        create_session_redis_client(BROKEN_REDIS_URL, CLIENT_TIMEOUT_SECONDS)
    assert raised.value.__cause__ is not None
    assert LEAKED_REDIS_CREDENTIAL not in str(raised.value)
    assert LEAKED_REDIS_CREDENTIAL not in caplog.text
    assert "action=create_session_cache_client" in caplog.text
