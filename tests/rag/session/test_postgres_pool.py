import logging
from collections.abc import Generator
from contextlib import contextmanager

import pytest

from kant4.rag.session import (
    LazyPostgresPool,
    SessionDatabaseConnectionError,
    SessionDatabasePoolCloseError,
)
from kant4.rag.session import postgres_pool as postgres_pool_module
from kant4.rag.session.postgres_pool import (
    CLOSE_POOL_ACTION,
    CONNECT_ACTION,
    OPEN_POOL_ACTION,
    POOL_MIN_SIZE,
    POOL_RECONNECT_TIMEOUT_SECONDS,
)
from tests.rag.session.builders import (
    FAILURE_MESSAGE,
    LEAKED_CREDENTIAL,
    LEAKED_DATABASE_URL,
)

TIMEOUT_SECONDS = 1.5
POOL_MAX = 3
TWO_ATTEMPTS = 2


class FakePooledConnection:
    pass


class FakeConnectionPool:
    def __init__(self, conninfo: str, options: dict[str, object]) -> None:
        self.conninfo = conninfo
        self.options = options
        self.opened = False
        self.closed_timeouts: list[float | None] = []
        self.close_failure: Exception | None = None
        self.open_failure: Exception | None = None
        self.connection_failure: Exception | None = None
        self.requested_timeouts: list[float | None] = []
        self.pooled_connection = FakePooledConnection()
        self.exception_seen_on_exit: BaseException | None = None

    def open(self) -> None:
        if self.open_failure is not None:
            raise self.open_failure
        self.opened = True

    def close(self, timeout: float | None = None) -> None:
        self.closed_timeouts.append(timeout)
        if self.close_failure is not None:
            raise self.close_failure

    @contextmanager
    def connection(
        self, timeout: float | None = None
    ) -> Generator[FakePooledConnection]:
        self.requested_timeouts.append(timeout)
        if self.connection_failure is not None:
            raise self.connection_failure
        try:
            yield self.pooled_connection
        except BaseException as error:
            self.exception_seen_on_exit = error
            raise


class FakeConnectionPoolFactory:
    def __init__(self) -> None:
        self.pools: list[FakeConnectionPool] = []
        self.open_failure: Exception | None = None
        self.connection_failure: Exception | None = None

    def __call__(self, conninfo: str, **options: object) -> FakeConnectionPool:
        pool = FakeConnectionPool(conninfo, options)
        pool.open_failure = self.open_failure
        pool.connection_failure = self.connection_failure
        self.pools.append(pool)
        return pool

    def check_connection(self, connection: object) -> None:
        return None


@pytest.fixture
def pool_factory(monkeypatch: pytest.MonkeyPatch) -> FakeConnectionPoolFactory:
    factory = FakeConnectionPoolFactory()
    monkeypatch.setattr(postgres_pool_module, "ConnectionPool", factory)
    return factory


def build_pool(timeout_seconds: float = TIMEOUT_SECONDS) -> LazyPostgresPool:
    return LazyPostgresPool(LEAKED_DATABASE_URL, timeout_seconds, POOL_MAX)


def test_creating_the_pool_object_builds_no_connection_pool(
    pool_factory: FakeConnectionPoolFactory,
) -> None:
    build_pool()
    assert pool_factory.pools == []


def test_first_use_builds_and_opens_one_pool_with_the_configured_limits(
    pool_factory: FakeConnectionPoolFactory,
) -> None:
    with build_pool().open_connection():
        pass
    [pool] = pool_factory.pools
    assert pool.opened
    assert pool.conninfo == LEAKED_DATABASE_URL
    assert pool.options["min_size"] == POOL_MIN_SIZE
    assert pool.options["max_size"] == POOL_MAX
    assert pool.options["open"] is False
    assert pool.options["timeout"] == TIMEOUT_SECONDS
    assert pool.options["reconnect_timeout"] == POOL_RECONNECT_TIMEOUT_SECONDS
    assert pool.options["check"] == pool_factory.check_connection


@pytest.mark.parametrize(
    ("timeout_seconds", "connect_timeout", "statement_timeout_milliseconds"),
    [(2.0, 2, 2000), (0.5, 1, 500), (2.5, 3, 2500)],
)
def test_connect_and_statement_timeouts_follow_the_configured_seconds(
    pool_factory: FakeConnectionPoolFactory,
    timeout_seconds: float,
    connect_timeout: int,
    statement_timeout_milliseconds: int,
) -> None:
    with build_pool(timeout_seconds).open_connection():
        pass
    assert pool_factory.pools[0].options["kwargs"] == {
        "connect_timeout": connect_timeout,
        "options": (
            f"-c statement_timeout={statement_timeout_milliseconds} -c TimeZone=UTC"
        ),
    }


def test_the_pool_is_built_once_and_reused_for_every_connection(
    pool_factory: FakeConnectionPoolFactory,
) -> None:
    lazy_pool = build_pool()
    with lazy_pool.open_connection():
        pass
    with lazy_pool.open_connection():
        pass
    assert len(pool_factory.pools) == 1
    assert pool_factory.pools[0].requested_timeouts == [TIMEOUT_SECONDS] * TWO_ATTEMPTS


def test_connection_hands_out_the_pooled_connection(
    pool_factory: FakeConnectionPoolFactory,
) -> None:
    with build_pool().open_connection() as connection:
        assert isinstance(connection, FakePooledConnection)
        assert connection is pool_factory.pools[0].pooled_connection


def test_an_error_inside_the_block_reaches_the_pool_and_stays_the_same_error(
    pool_factory: FakeConnectionPoolFactory,
) -> None:
    block_error = ValueError("statement failed")
    with pytest.raises(ValueError) as raised, build_pool().open_connection():
        raise block_error
    assert raised.value is block_error
    assert pool_factory.pools[0].exception_seen_on_exit is block_error


def test_a_connection_that_cannot_be_obtained_becomes_the_named_connection_error(
    pool_factory: FakeConnectionPoolFactory, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    pool_factory.connection_failure = TimeoutError(FAILURE_MESSAGE)
    with (
        pytest.raises(SessionDatabaseConnectionError) as raised,
        build_pool().open_connection(),
    ):
        pass
    assert isinstance(raised.value.__cause__, TimeoutError)
    message = caplog.records[0].getMessage()
    assert f"action={CONNECT_ACTION}" in message
    assert "error=SessionDatabaseConnectionError" in message
    assert "cause=TimeoutError" in message
    assert LEAKED_DATABASE_URL not in caplog.text
    assert LEAKED_CREDENTIAL not in caplog.text
    assert LEAKED_CREDENTIAL not in raised.value.message


def test_a_pool_that_cannot_be_opened_becomes_the_named_connection_error(
    pool_factory: FakeConnectionPoolFactory, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    pool_factory.open_failure = RuntimeError(FAILURE_MESSAGE)
    with (
        pytest.raises(SessionDatabaseConnectionError) as raised,
        build_pool().open_connection(),
    ):
        pass
    assert isinstance(raised.value.__cause__, RuntimeError)
    assert f"action={OPEN_POOL_ACTION}" in caplog.records[0].getMessage()
    assert LEAKED_CREDENTIAL not in caplog.text


def test_a_pool_that_failed_to_open_is_built_again_on_the_next_use(
    pool_factory: FakeConnectionPoolFactory,
) -> None:
    lazy_pool = build_pool()
    pool_factory.open_failure = RuntimeError("cannot start workers")
    with pytest.raises(SessionDatabaseConnectionError), lazy_pool.open_connection():
        pass
    pool_factory.open_failure = None
    with lazy_pool.open_connection() as connection:
        assert isinstance(connection, FakePooledConnection)
    assert len(pool_factory.pools) == TWO_ATTEMPTS


def test_close_closes_the_opened_pool_with_the_configured_timeout(
    pool_factory: FakeConnectionPoolFactory,
) -> None:
    pool = build_pool()
    with pool.open_connection():
        pass
    pool.close()
    assert pool_factory.pools[0].closed_timeouts == [TIMEOUT_SECONDS]


def test_close_without_ever_opening_a_pool_does_nothing(
    pool_factory: FakeConnectionPoolFactory,
) -> None:
    build_pool().close()
    assert pool_factory.pools == []


def test_closing_twice_closes_the_pool_only_once(
    pool_factory: FakeConnectionPoolFactory,
) -> None:
    pool = build_pool()
    with pool.open_connection():
        pass
    pool.close()
    pool.close()
    assert len(pool_factory.pools[0].closed_timeouts) == 1


def test_a_pool_opens_again_after_it_was_closed(
    pool_factory: FakeConnectionPoolFactory,
) -> None:
    pool = build_pool()
    with pool.open_connection():
        pass
    pool.close()
    with pool.open_connection():
        pass
    assert len(pool_factory.pools) == TWO_ATTEMPTS


def test_close_failure_becomes_the_named_error_without_the_address(
    pool_factory: FakeConnectionPoolFactory, caplog: pytest.LogCaptureFixture
) -> None:
    pool = build_pool()
    with pool.open_connection():
        pass
    failure = RuntimeError(FAILURE_MESSAGE)
    pool_factory.pools[0].close_failure = failure
    caplog.set_level(logging.WARNING)
    with pytest.raises(SessionDatabasePoolCloseError) as raised:
        pool.close()
    assert raised.value.__cause__ is failure
    assert f"action={CLOSE_POOL_ACTION}" in caplog.text
    assert "error=SessionDatabasePoolCloseError" in caplog.text
    assert LEAKED_CREDENTIAL not in caplog.text
    assert LEAKED_CREDENTIAL not in str(raised.value)
