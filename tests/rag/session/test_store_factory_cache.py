import logging

import pytest
from pydantic import SecretStr

from kant4.rag.session import (
    CachedSessionStore,
    NoSessionStore,
    PostgresSessionStore,
    SessionRecorder,
    clear_session_store_cache,
    create_session_store,
)
from kant4.shared_model.errors import InvalidInputError
from kant4.shared_model.interfaces import SessionService
from kant4.util import (
    CacheSettings,
    SessionSettings,
    SessionStoreKind,
    Settings,
)
from tests.rag.session.builders import LEAKED_DATABASE_URL
from tests.rag.session.cache_builders import LEAKED_REDIS_URL
from tests.rag.session.fakes import FakeSessionDatabase

OTHER_REDIS_URL = "redis://redis:6379/1"
TWO_BUILDS = 2


def build_settings(
    store: SessionStoreKind = SessionStoreKind.POSTGRES,
    session_cache_enabled: bool = True,
    redis_url: str | None = LEAKED_REDIS_URL,
) -> Settings:
    return Settings(
        session=SessionSettings(
            store=store, database_url=SecretStr(LEAKED_DATABASE_URL)
        ),
        cache=CacheSettings(
            redis_url=None if redis_url is None else SecretStr(redis_url),
            session_cache_enabled=session_cache_enabled,
        ),
    )


def test_postgres_store_with_the_session_cache_on_is_the_cached_store(
    fake_session_database: FakeSessionDatabase,
) -> None:
    store = create_session_store(build_settings())
    assert isinstance(store, CachedSessionStore)
    assert isinstance(store, SessionRecorder)
    assert isinstance(store, SessionService)
    assert fake_session_database.connection_count == 0


def test_postgres_store_with_the_session_cache_off_stays_the_plain_store(
    fake_session_database: FakeSessionDatabase,
) -> None:
    store = create_session_store(build_settings(session_cache_enabled=False))
    assert isinstance(store, PostgresSessionStore)


def test_same_settings_give_the_same_cached_store(
    fake_session_database: FakeSessionDatabase,
) -> None:
    first_store = create_session_store(build_settings())
    assert create_session_store(build_settings()) is first_store
    assert len(fake_session_database.pool_requests) == 1


def test_another_redis_address_gives_another_store(
    fake_session_database: FakeSessionDatabase,
) -> None:
    first_store = create_session_store(build_settings())
    other_store = create_session_store(build_settings(redis_url=OTHER_REDIS_URL))
    assert other_store is not first_store
    assert len(fake_session_database.pool_requests) == TWO_BUILDS


def test_turning_the_cache_on_gives_another_store_than_leaving_it_off(
    fake_session_database: FakeSessionDatabase,
) -> None:
    plain_store = create_session_store(build_settings(session_cache_enabled=False))
    cached_store = create_session_store(build_settings())
    assert cached_store is not plain_store


def test_cache_on_without_a_redis_address_is_an_invalid_input(
    fake_session_database: FakeSessionDatabase,
) -> None:
    with pytest.raises(InvalidInputError, match="REDIS_URL"):
        create_session_store(build_settings(redis_url=None))


def test_cache_on_without_the_postgres_store_is_ignored_with_one_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    clear_session_store_cache()
    caplog.set_level(logging.WARNING)
    settings = build_settings(store=SessionStoreKind.NONE)
    first_store = create_session_store(settings)
    second_store = create_session_store(settings)
    assert isinstance(first_store, NoSessionStore)
    assert second_store is first_store
    [record] = caplog.records
    assert "SESSION_CACHE_ENABLED" in record.getMessage()
    assert LEAKED_REDIS_URL not in caplog.text
    clear_session_store_cache()
