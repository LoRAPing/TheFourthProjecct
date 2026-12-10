import math
import threading
from collections.abc import Generator
from contextlib import ExitStack, contextmanager

from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from kant4.rag.session.connection_protocols import SessionConnection
from kant4.rag.session.errors import (
    SessionDatabaseConnectionError,
    SessionDatabasePoolCloseError,
    wrap_session_errors,
)

OPEN_POOL_ACTION = "open_session_database_pool"
CLOSE_POOL_ACTION = "close_session_database_pool"
CONNECT_ACTION = "connect_session_database"
POOL_NAME = "kant4-session"
POOL_MIN_SIZE = 1
POOL_RECONNECT_TIMEOUT_SECONDS = 10.0
POOL_TIME_ZONE = "UTC"
MILLISECONDS_PER_SECOND = 1000


def build_server_options(timeout_seconds: float) -> str:
    statement_timeout_milliseconds = math.ceil(
        timeout_seconds * MILLISECONDS_PER_SECOND
    )
    return (
        f"-c statement_timeout={statement_timeout_milliseconds} "
        f"-c TimeZone={POOL_TIME_ZONE}"
    )


class LazyPostgresPool:
    def __init__(
        self, database_url: str, timeout_seconds: float, pool_max: int
    ) -> None:
        self._database_url = database_url
        self._timeout_seconds = timeout_seconds
        self._pool_max = pool_max
        self._pool: ConnectionPool[Connection[TupleRow]] | None = None
        self._pool_lock = threading.Lock()

    @contextmanager
    def open_connection(self) -> Generator[SessionConnection]:
        with ExitStack() as open_connections:
            with wrap_session_errors(
                SessionDatabaseConnectionError, CONNECT_ACTION, None
            ):
                connection = open_connections.enter_context(
                    self._find_or_open_pool().connection(timeout=self._timeout_seconds)
                )
            yield connection

    def close(self) -> None:
        with self._pool_lock:
            pool = self._pool
            self._pool = None
        if pool is None:
            return
        with wrap_session_errors(
            SessionDatabasePoolCloseError, CLOSE_POOL_ACTION, None
        ):
            pool.close(timeout=self._timeout_seconds)

    def _find_or_open_pool(self) -> ConnectionPool[Connection[TupleRow]]:
        with self._pool_lock:
            if self._pool is None:
                with wrap_session_errors(
                    SessionDatabaseConnectionError, OPEN_POOL_ACTION, None
                ):
                    self._pool = self._build_open_pool()
            return self._pool

    def _build_open_pool(self) -> ConnectionPool[Connection[TupleRow]]:
        pool: ConnectionPool[Connection[TupleRow]] = ConnectionPool(
            self._database_url,
            min_size=POOL_MIN_SIZE,
            max_size=self._pool_max,
            open=False,
            name=POOL_NAME,
            timeout=self._timeout_seconds,
            reconnect_timeout=POOL_RECONNECT_TIMEOUT_SECONDS,
            check=ConnectionPool.check_connection,
            kwargs={
                "connect_timeout": math.ceil(self._timeout_seconds),
                "options": build_server_options(self._timeout_seconds),
            },
        )
        pool.open()
        return pool
