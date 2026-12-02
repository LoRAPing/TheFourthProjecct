import logging
from collections.abc import Callable, Coroutine
from dataclasses import dataclass

import pytest

from kant4.rag.session import (
    PostgresSessionStore,
    SessionDatabaseConnectionError,
    SessionHistoryReadError,
    SessionIdInvalidError,
    SessionSchemaCreationError,
    SessionStoreError,
    SessionTurnAppendError,
    SessionTurnPayloadError,
)
from kant4.rag.session.sql_statements import (
    CREATE_SESSIONS_TABLE,
    INSERT_TURN,
    SELECT_SESSION_WITH_LATEST_TURNS,
    UPSERT_SESSION_AND_COUNT_TURN,
)
from kant4.shared_model.errors import ContractError
from tests.rag.session.builders import (
    FAILURE_MESSAGE,
    LEAKED_CREDENTIAL,
    LEAKED_DATABASE_URL,
    SESSION_ID,
    TURN_ANSWER,
    TURN_QUESTION,
    build_store,
    build_turn,
)
from tests.rag.session.fakes import FakeSessionDatabase, StoredTurn

DEFAULT_PAGE_LIMIT = 20
TWO_ATTEMPTS = 2
SESSION_ID_PREFIX = SESSION_ID[:8]

StoreOperation = Callable[[PostgresSessionStore], Coroutine[None, None, None]]
DatabaseSetup = Callable[[FakeSessionDatabase], None]


@dataclass(frozen=True)
class ErrorPathCase:
    label: str
    prepare_database: DatabaseSetup
    operation: StoreOperation
    error_type: type[ContractError]
    action: str


def prepare_nothing(database: FakeSessionDatabase) -> None:
    return None


def make_schema_creation_fail(database: FakeSessionDatabase) -> None:
    database.failures[CREATE_SESSIONS_TABLE] = ConnectionError(FAILURE_MESSAGE)


def make_session_upsert_fail(database: FakeSessionDatabase) -> None:
    database.failures[UPSERT_SESSION_AND_COUNT_TURN] = ConnectionError(FAILURE_MESSAGE)


def make_turn_insert_fail(database: FakeSessionDatabase) -> None:
    database.failures[INSERT_TURN] = ConnectionError(FAILURE_MESSAGE)


def make_history_select_fail(database: FakeSessionDatabase) -> None:
    database.failures[SELECT_SESSION_WITH_LATEST_TURNS] = ConnectionError(
        FAILURE_MESSAGE
    )


def make_upsert_return_no_row(database: FakeSessionDatabase) -> None:
    database.omit_upsert_row = True


def store_one_unreadable_turn(database: FakeSessionDatabase) -> None:
    store, _ = build_store(database)
    store.append_turn(SESSION_ID, build_turn(1))
    stored_turn = database.turns[(SESSION_ID, 1)]
    database.turns[(SESSION_ID, 1)] = StoredTurn(
        stored_turn.request_id, stored_turn.asked_at, {"question": TURN_QUESTION}
    )


async def append_one_turn(store: PostgresSessionStore) -> None:
    store.append_turn(SESSION_ID, build_turn(1, question=TURN_QUESTION))


async def read_session_history(store: PostgresSessionStore) -> None:
    await store.get_session(SESSION_ID, DEFAULT_PAGE_LIMIT)


async def append_turn_with_invalid_id(store: PostgresSessionStore) -> None:
    store.append_turn("short", build_turn(1))


async def read_session_with_invalid_id(store: PostgresSessionStore) -> None:
    await store.get_session("short", DEFAULT_PAGE_LIMIT)


ERROR_PATH_CASES = [
    ErrorPathCase(
        "schema_creation_on_append",
        make_schema_creation_fail,
        append_one_turn,
        SessionSchemaCreationError,
        "create_session_schema",
    ),
    ErrorPathCase(
        "schema_creation_on_read",
        make_schema_creation_fail,
        read_session_history,
        SessionSchemaCreationError,
        "create_session_schema",
    ),
    ErrorPathCase(
        "session_upsert",
        make_session_upsert_fail,
        append_one_turn,
        SessionTurnAppendError,
        "append_session_turn",
    ),
    ErrorPathCase(
        "turn_insert",
        make_turn_insert_fail,
        append_one_turn,
        SessionTurnAppendError,
        "append_session_turn",
    ),
    ErrorPathCase(
        "history_select",
        make_history_select_fail,
        read_session_history,
        SessionHistoryReadError,
        "read_session_history",
    ),
    ErrorPathCase(
        "unreadable_stored_turn",
        store_one_unreadable_turn,
        read_session_history,
        SessionTurnPayloadError,
        "parse_session_turn",
    ),
]


async def run_failing_operation(
    case: ErrorPathCase, database: FakeSessionDatabase
) -> ContractError:
    case.prepare_database(database)
    store, _ = build_store(database)
    with pytest.raises(case.error_type) as raised:
        await case.operation(store)
    return raised.value


@pytest.mark.parametrize("case", ERROR_PATH_CASES, ids=lambda case: case.label)
async def test_failure_becomes_the_named_error_with_the_library_error_as_cause(
    case: ErrorPathCase,
) -> None:
    error = await run_failing_operation(case, FakeSessionDatabase())
    assert type(error) is case.error_type
    assert isinstance(error, SessionStoreError)
    assert error.__cause__ is not None


@pytest.mark.parametrize("case", ERROR_PATH_CASES, ids=lambda case: case.label)
async def test_failure_logs_one_warning_with_action_and_error_class(
    case: ErrorPathCase, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    error = await run_failing_operation(case, FakeSessionDatabase())
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
    ]
    assert len(messages) == 1
    assert f"action={case.action}" in messages[0]
    assert f"error={type(error).__name__}" in messages[0]
    assert f"session={SESSION_ID_PREFIX}" in messages[0] or "session=-" in messages[0]


@pytest.mark.parametrize("case", ERROR_PATH_CASES, ids=lambda case: case.label)
async def test_failure_log_and_message_hold_no_question_answer_url_or_credential(
    case: ErrorPathCase, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    error = await run_failing_operation(case, FakeSessionDatabase())
    for leaked_text in (
        TURN_QUESTION,
        TURN_ANSWER,
        LEAKED_DATABASE_URL,
        LEAKED_CREDENTIAL,
        SESSION_ID,
    ):
        assert leaked_text not in caplog.text
        assert leaked_text not in error.message
    assert all(record.exc_info is None for record in caplog.records)


@pytest.mark.parametrize(
    "library_error",
    [RuntimeError("unexpected"), ValueError("bad value"), OSError("socket closed")],
    ids=lambda error: type(error).__name__,
)
async def test_unknown_exceptions_become_the_named_append_error(
    library_error: Exception,
) -> None:
    store, database = build_store()
    database.failures[INSERT_TURN] = library_error
    with pytest.raises(SessionTurnAppendError) as raised:
        store.append_turn(SESSION_ID, build_turn(1))
    assert raised.value.__cause__ is library_error


@pytest.mark.parametrize(
    "library_error",
    [RuntimeError("unexpected"), ValueError("bad value"), OSError("socket closed")],
    ids=lambda error: type(error).__name__,
)
async def test_unknown_exceptions_become_the_named_read_error(
    library_error: Exception,
) -> None:
    store, database = build_store()
    database.failures[SELECT_SESSION_WITH_LATEST_TURNS] = library_error
    with pytest.raises(SessionHistoryReadError) as raised:
        await store.get_session(SESSION_ID, DEFAULT_PAGE_LIMIT)
    assert raised.value.__cause__ is library_error


async def test_a_pool_that_cannot_hand_out_a_connection_stops_the_schema_step() -> None:
    store, database = build_store()
    database.connection_failure = SessionDatabaseConnectionError("연결 불가")
    with pytest.raises(SessionDatabaseConnectionError):
        store.append_turn(SESSION_ID, build_turn(1))
    assert database.statements == []


async def test_a_pool_failure_that_is_not_named_becomes_a_schema_creation_error() -> (
    None
):
    store, database = build_store()
    database.connection_failure = OSError("pool exploded")
    with pytest.raises(SessionSchemaCreationError) as raised:
        store.append_turn(SESSION_ID, build_turn(1))
    assert isinstance(raised.value.__cause__, OSError)


async def test_failed_schema_creation_is_retried_on_the_next_use() -> None:
    store, database = build_store()
    make_schema_creation_fail(database)
    with pytest.raises(SessionSchemaCreationError):
        store.append_turn(SESSION_ID, build_turn(1))
    database.failures.clear()
    store.append_turn(SESSION_ID, build_turn(1))
    assert database.sessions[SESSION_ID].turn_count == 1
    assert len(database.list_statements_for(CREATE_SESSIONS_TABLE)) == TWO_ATTEMPTS


async def test_failed_turn_insert_rolls_the_session_row_back() -> None:
    store, database = build_store()
    store.append_turn(SESSION_ID, build_turn(1))
    make_turn_insert_fail(database)
    with pytest.raises(SessionTurnAppendError):
        store.append_turn(SESSION_ID, build_turn(2))
    assert database.sessions[SESSION_ID].turn_count == 1
    assert (SESSION_ID, 2) not in database.turns
    assert database.rollback_count == 1


async def test_failed_append_leaves_the_store_usable() -> None:
    store, database = build_store()
    make_turn_insert_fail(database)
    with pytest.raises(SessionTurnAppendError):
        store.append_turn(SESSION_ID, build_turn(1))
    database.failures.clear()
    store.append_turn(SESSION_ID, build_turn(1))
    session_info = await store.get_session(SESSION_ID, DEFAULT_PAGE_LIMIT)
    assert session_info is not None
    assert session_info.turn_count == 1


async def test_upsert_without_a_returned_row_raises_a_logged_append_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    store, database = build_store()
    make_upsert_return_no_row(database)
    with pytest.raises(SessionTurnAppendError):
        store.append_turn(SESSION_ID, build_turn(1))
    assert "error=SessionTurnAppendError" in caplog.text
    assert "action=append_session_turn" in caplog.text
    assert database.sessions == {}
    assert database.rollback_count == 1


async def test_unreadable_stored_turn_is_an_error_and_not_a_missing_session() -> None:
    database = FakeSessionDatabase()
    store_one_unreadable_turn(database)
    store, _ = build_store(database)
    with pytest.raises(SessionTurnPayloadError):
        await store.get_session(SESSION_ID, DEFAULT_PAGE_LIMIT)


@pytest.mark.parametrize(
    "operation", [append_turn_with_invalid_id, read_session_with_invalid_id]
)
async def test_malformed_session_id_raises_a_logged_invalid_id_error(
    operation: StoreOperation, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    store, database = build_store()
    with pytest.raises(SessionIdInvalidError):
        await operation(store)
    assert "error=SessionIdInvalidError" in caplog.text
    assert database.connection_count == 0
