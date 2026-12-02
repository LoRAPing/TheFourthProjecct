import copy
import json
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import LiteralString

from kant4.rag.session.connection_protocols import (
    SessionConnection,
    SqlParameter,
    SqlRow,
)
from kant4.rag.session.sql_statements import (
    INSERT_TURN,
    SELECT_SESSION_WITH_LATEST_TURNS,
    UPSERT_SESSION_AND_COUNT_TURN,
)

SESSION_ID_INDEX = 0
LIMIT_INDEX = 0
SELECT_SESSION_ID_INDEX = 1
ASKED_AT_INDEX = 2
LAST_ACTIVE_AT_INDEX = 2
SEQUENCE_INDEX = 1
REQUEST_ID_INDEX = 2
INSERT_ASKED_AT_INDEX = 3
TURN_JSON_INDEX = 4


@dataclass
class StoredSession:
    created_at: datetime
    last_active_at: datetime
    turn_count: int


@dataclass
class StoredTurn:
    request_id: str
    asked_at: datetime
    turn: object


@dataclass(frozen=True)
class ExecutedStatement:
    query: str
    params: tuple[SqlParameter, ...]


@dataclass(frozen=True)
class PoolRequest:
    database_url: str
    timeout_seconds: float
    pool_max: int


def read_int_parameter(value: SqlParameter) -> int:
    assert isinstance(value, int)
    return value


def read_datetime_parameter(value: SqlParameter) -> datetime:
    assert isinstance(value, datetime)
    return value


class FakeCursor:
    def __init__(self, rows: list[SqlRow]) -> None:
        self._rows = rows

    def fetchone(self) -> SqlRow | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[SqlRow]:
        return list(self._rows)


class FakeConnection:
    def __init__(self, database: "FakeSessionDatabase") -> None:
        self._database = database

    def execute(
        self, query: LiteralString, params: Sequence[SqlParameter] | None = None
    ) -> FakeCursor:
        parameters = () if params is None else tuple(params)
        self._database.statements.append(ExecutedStatement(query, parameters))
        failure = self._database.failures.get(query)
        if failure is not None:
            raise failure
        return FakeCursor(self._database.run_statement(query, parameters))


class FakeSessionDatabase:
    def __init__(self) -> None:
        self.sessions: dict[str, StoredSession] = {}
        self.turns: dict[tuple[str, int], StoredTurn] = {}
        self.statements: list[ExecutedStatement] = []
        self.failures: dict[str, Exception] = {}
        self.connection_failure: Exception | None = None
        self.omit_upsert_row = False
        self.connection_count = 0
        self.commit_count = 0
        self.rollback_count = 0
        self.pool_requests: list[PoolRequest] = []
        self.close_count = 0

    @contextmanager
    def open_connection(self) -> Generator[SessionConnection]:
        if self.connection_failure is not None:
            raise self.connection_failure
        self.connection_count += 1
        snapshot = (copy.deepcopy(self.sessions), copy.deepcopy(self.turns))
        try:
            yield FakeConnection(self)
        except BaseException:
            self.sessions, self.turns = snapshot
            self.rollback_count += 1
            raise
        self.commit_count += 1

    def close(self) -> None:
        self.close_count += 1

    def create_pool(
        self, database_url: str, timeout_seconds: float, pool_max: int
    ) -> "FakeSessionDatabase":
        self.pool_requests.append(PoolRequest(database_url, timeout_seconds, pool_max))
        return self

    def run_statement(
        self, query: str, params: tuple[SqlParameter, ...]
    ) -> list[SqlRow]:
        if query == UPSERT_SESSION_AND_COUNT_TURN:
            return self._upsert_session(params)
        if query == INSERT_TURN:
            return self._insert_turn(params)
        if query == SELECT_SESSION_WITH_LATEST_TURNS:
            return self._select_session(params)
        return []

    def list_statements_for(self, query: str) -> list[ExecutedStatement]:
        return [statement for statement in self.statements if statement.query == query]

    def _upsert_session(self, params: tuple[SqlParameter, ...]) -> list[SqlRow]:
        session_id = str(params[SESSION_ID_INDEX])
        asked_at = read_datetime_parameter(params[ASKED_AT_INDEX])
        stored_session = self.sessions.get(session_id)
        if stored_session is None:
            stored_session = StoredSession(asked_at, asked_at, 0)
            self.sessions[session_id] = stored_session
        stored_session.turn_count += 1
        stored_session.last_active_at = max(stored_session.last_active_at, asked_at)
        return [] if self.omit_upsert_row else [(stored_session.turn_count,)]

    def _insert_turn(self, params: tuple[SqlParameter, ...]) -> list[SqlRow]:
        key = (
            str(params[SESSION_ID_INDEX]),
            read_int_parameter(params[SEQUENCE_INDEX]),
        )
        if key in self.turns:
            raise ValueError("duplicate key value violates unique constraint")
        self.turns[key] = StoredTurn(
            request_id=str(params[REQUEST_ID_INDEX]),
            asked_at=read_datetime_parameter(params[INSERT_ASKED_AT_INDEX]),
            turn=json.loads(str(params[TURN_JSON_INDEX])),
        )
        return []

    def _select_session(self, params: tuple[SqlParameter, ...]) -> list[SqlRow]:
        limit = read_int_parameter(params[LIMIT_INDEX])
        session_id = str(params[SELECT_SESSION_ID_INDEX])
        stored_session = self.sessions.get(session_id)
        if stored_session is None:
            return []
        sequence_numbers = sorted(
            sequence for stored_id, sequence in self.turns if stored_id == session_id
        )
        latest_sequences = sequence_numbers[len(sequence_numbers) - limit :]
        header = (
            stored_session.created_at,
            stored_session.last_active_at,
            stored_session.turn_count,
        )
        if not latest_sequences or limit == 0:
            return [(*header, None)]
        return [
            (*header, self.turns[(session_id, sequence)].turn)
            for sequence in latest_sequences
        ]
