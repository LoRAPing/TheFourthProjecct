import logging

import pytest
from fakeredis import FakeRedis, FakeServer
from pydantic import SecretStr
from redis.exceptions import RedisError

from kant4.rag import assembly
from kant4.rag.assembly import close_rag_resources
from kant4.rag.cache import (
    AnswerCacheCloseError,
    RedisAnswerCache,
    clear_answer_cache_instances,
    close_answer_caches,
    create_answer_cache,
)
from kant4.rag.session import (
    CachedSessionStore,
    PostgresSessionStore,
    RedisSessionCache,
    SessionCacheCloseError,
    clear_session_store_cache,
    close_session_stores,
    create_session_store,
)
from kant4.util import (
    CacheSettings,
    GuardedCaller,
    SessionSettings,
    SessionStoreKind,
    Settings,
)
from tests.rag.cache.builders import LEAKED_CREDENTIAL
from tests.rag.session.builders import LEAKED_DATABASE_URL, build_store
from tests.rag.session.cache_builders import (
    LEAKED_REDIS_URL,
    build_cached_store_harness,
)
from tests.rag.session.fakes import FakeSessionDatabase

CLOSE_FAILURE_MESSAGE = f"cannot close {LEAKED_REDIS_URL}"
TTL_SECONDS = 60
CLOSE_STEP_ACTIONS = (
    "close_qdrant_index_stores",
    "close_session_stores",
    "close_answer_caches",
)


class CountingClient(FakeRedis):
    def __init__(self, failure: Exception | None = None) -> None:
        super().__init__(server=FakeServer(), decode_responses=True)
        self.close_calls = 0
        self.close_failure = failure

    def close(self, *arguments: object, **options: object) -> None:
        self.close_calls += 1
        if self.close_failure is not None:
            raise self.close_failure


class SpyGuardedCaller(GuardedCaller):
    def __init__(self) -> None:
        super().__init__(1.0, 1.0, ())
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1
        super().close()


class FailingCloseStore(PostgresSessionStore):
    def close(self) -> None:
        raise RuntimeError("database close failed")


def build_postgres_session_settings() -> Settings:
    return Settings(
        session=SessionSettings(
            store=SessionStoreKind.POSTGRES,
            database_url=SecretStr(LEAKED_DATABASE_URL),
        )
    )


def test_postgres_store_close_closes_its_pool() -> None:
    store, database = build_store()
    store.close()
    assert database.close_count == 1


def test_redis_session_cache_close_closes_client_and_guard() -> None:
    client = CountingClient()
    guard = SpyGuardedCaller()
    RedisSessionCache(client, TTL_SECONDS, guard).close()
    assert client.close_calls == 1
    assert guard.close_calls == 1


def test_redis_session_cache_close_failure_is_named_logged_and_closes_guard(
    caplog: pytest.LogCaptureFixture,
) -> None:
    failure = RedisError(CLOSE_FAILURE_MESSAGE)
    guard = SpyGuardedCaller()
    caplog.set_level(logging.WARNING)
    with pytest.raises(SessionCacheCloseError) as raised:
        RedisSessionCache(CountingClient(failure), TTL_SECONDS, guard).close()
    assert raised.value.__cause__ is failure
    assert guard.close_calls == 1
    assert "action=close_session_cache_client" in caplog.text
    assert "error=SessionCacheCloseError" in caplog.text
    assert LEAKED_CREDENTIAL not in caplog.text


def test_cached_store_close_closes_the_database_pool() -> None:
    harness = build_cached_store_harness()
    harness.cached_store.close()
    assert harness.database.close_count == 1


def test_cached_store_close_still_closes_the_cache_when_the_database_close_fails() -> (
    None
):
    client = CountingClient()
    guard = SpyGuardedCaller()
    cache = RedisSessionCache(client, TTL_SECONDS, guard)
    store = CachedSessionStore(FailingCloseStore(FakeSessionDatabase()), cache)
    with pytest.raises(RuntimeError):
        store.close()
    assert client.close_calls == 1
    assert guard.close_calls == 1


def test_redis_answer_cache_close_closes_client_and_guard() -> None:
    client = CountingClient()
    guard = SpyGuardedCaller()
    RedisAnswerCache(client, TTL_SECONDS, guard).close()
    assert client.close_calls == 1
    assert guard.close_calls == 1


def test_redis_answer_cache_close_failure_is_named_and_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    failure = RedisError(CLOSE_FAILURE_MESSAGE)
    guard = SpyGuardedCaller()
    caplog.set_level(logging.WARNING)
    with pytest.raises(AnswerCacheCloseError) as raised:
        RedisAnswerCache(CountingClient(failure), TTL_SECONDS, guard).close()
    assert raised.value.__cause__ is failure
    assert guard.close_calls == 1
    assert "action=close_answer_cache_client" in caplog.text
    assert "error=AnswerCacheCloseError" in caplog.text
    assert LEAKED_CREDENTIAL not in caplog.text


def test_close_session_stores_closes_the_created_store_and_forgets_it(
    fake_session_database: FakeSessionDatabase,
) -> None:
    settings = build_postgres_session_settings()
    first_store = create_session_store(settings)
    close_session_stores()
    close_session_stores()
    assert fake_session_database.close_count == 1
    assert create_session_store(settings) is not first_store


def test_close_session_stores_with_no_store_created_does_nothing() -> None:
    clear_session_store_cache()
    close_session_stores()


def test_close_answer_caches_closes_the_created_cache_and_forgets_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = CountingClient()

    def create_counting_client(
        redis_url: str, timeout_seconds: float
    ) -> CountingClient:
        return client

    monkeypatch.setattr(
        "kant4.rag.cache.cache_factory.create_redis_client", create_counting_client
    )
    clear_answer_cache_instances()
    settings = CacheSettings(
        redis_url=SecretStr(LEAKED_REDIS_URL), answer_cache_enabled=True
    )
    first_cache = create_answer_cache(settings)
    close_answer_caches()
    close_answer_caches()
    assert client.close_calls == 1
    assert create_answer_cache(settings) is not first_cache
    clear_answer_cache_instances()


def test_close_rag_resources_runs_every_step_even_when_one_fails(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    called_actions: list[str] = []

    def build_step(action: str, failure: Exception | None = None) -> object:
        def run_step() -> None:
            called_actions.append(action)
            if failure is not None:
                raise failure

        return run_step

    steps = tuple(
        (
            action,
            build_step(
                action,
                SessionCacheCloseError("closing failed")
                if action == "close_session_stores"
                else None,
            ),
        )
        for action in CLOSE_STEP_ACTIONS
    )
    monkeypatch.setattr(assembly, "CLOSE_RESOURCE_STEPS", steps)
    caplog.set_level(logging.WARNING)
    close_rag_resources()
    assert called_actions == list(CLOSE_STEP_ACTIONS)
    assert "action=close_session_stores error=SessionCacheCloseError" in caplog.text


def test_close_rag_resources_is_safe_to_call_twice() -> None:
    close_rag_resources()
    close_rag_resources()
