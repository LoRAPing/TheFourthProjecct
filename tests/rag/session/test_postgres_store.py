import json
from datetime import UTC

import pytest

from kant4.observability import TraceTextMasker
from kant4.rag.session import (
    PostgresSessionStore,
    SessionIdInvalidError,
    SessionRecorder,
)
from kant4.rag.session.sql_statements import (
    ACQUIRE_SCHEMA_LOCK,
    CREATE_SESSIONS_TABLE,
    CREATE_TURNS_TABLE,
    INSERT_TURN,
    SCHEMA_LOCK_ID,
    SELECT_SESSION_WITH_LATEST_TURNS,
    UPSERT_SESSION_AND_COUNT_TURN,
)
from kant4.shared_model.interfaces import SessionService
from kant4.shared_model.types import AnswerStatus, SessionTurn
from tests.rag.session.builders import (
    OTHER_SESSION_ID,
    SESSION_ID,
    build_store,
    build_turn,
)
from tests.rag.session.fakes import FakeSessionDatabase

THREE_TURNS = 3
TWO_TURNS = 2
DEFAULT_PAGE_LIMIT = 20


def append_turns(
    store: PostgresSessionStore, count: int, session_id: str = SESSION_ID
) -> list[SessionTurn]:
    turns = [build_turn(number) for number in range(1, count + 1)]
    for turn in turns:
        store.append_turn(session_id, turn)
    return turns


def test_postgres_store_satisfies_both_session_protocols() -> None:
    store, _ = build_store()
    assert isinstance(store, SessionRecorder)
    assert isinstance(store, SessionService)


def test_append_turn_creates_the_schema_once_under_an_advisory_lock() -> None:
    store, database = build_store()
    append_turns(store, TWO_TURNS)
    schema_queries = [
        statement.query
        for statement in database.statements
        if statement.query
        in {ACQUIRE_SCHEMA_LOCK, CREATE_SESSIONS_TABLE, CREATE_TURNS_TABLE}
    ]
    assert schema_queries == [
        ACQUIRE_SCHEMA_LOCK,
        CREATE_SESSIONS_TABLE,
        CREATE_TURNS_TABLE,
    ]
    assert database.statements[0].params == (SCHEMA_LOCK_ID,)


def test_append_turn_never_touches_the_database_when_the_store_is_only_created() -> (
    None
):
    _, database = build_store()
    assert database.connection_count == 0
    assert database.statements == []


def test_append_turn_runs_upsert_then_insert_in_one_transaction() -> None:
    store, database = build_store()
    turn = build_turn(1)
    store.append_turn(SESSION_ID, turn)
    connections_after_schema = database.connection_count - 1
    assert connections_after_schema == 1
    assert database.commit_count == database.connection_count
    queries = [statement.query for statement in database.statements]
    assert queries[-2:] == [UPSERT_SESSION_AND_COUNT_TURN, INSERT_TURN]


def test_append_turn_sends_session_times_and_the_sequence_from_the_upsert() -> None:
    store, database = build_store()
    turn = build_turn(1)
    store.append_turn(SESSION_ID, turn)
    [upsert] = database.list_statements_for(UPSERT_SESSION_AND_COUNT_TURN)
    [insert] = database.list_statements_for(INSERT_TURN)
    assert upsert.params == (SESSION_ID, turn.asked_at, turn.asked_at)
    assert insert.params[:4] == (SESSION_ID, 1, turn.request_id, turn.asked_at)


def test_append_turn_serializes_the_turn_as_json_for_the_jsonb_column() -> None:
    store, database = build_store()
    turn = build_turn(1)
    store.append_turn(SESSION_ID, turn)
    [insert] = database.list_statements_for(INSERT_TURN)
    serialized_turn = insert.params[4]
    assert isinstance(serialized_turn, str)
    assert SessionTurn.model_validate(json.loads(serialized_turn)) == turn


def test_append_turn_numbers_turns_from_one_without_gaps() -> None:
    store, database = build_store()
    append_turns(store, THREE_TURNS)
    sequences = [
        statement.params[1] for statement in database.list_statements_for(INSERT_TURN)
    ]
    assert sequences == [1, 2, THREE_TURNS]
    assert database.sessions[SESSION_ID].turn_count == THREE_TURNS


def test_append_turn_keeps_the_sequences_of_different_sessions_apart() -> None:
    store, database = build_store()
    append_turns(store, TWO_TURNS)
    append_turns(store, 1, OTHER_SESSION_ID)
    assert database.sessions[SESSION_ID].turn_count == TWO_TURNS
    assert database.sessions[OTHER_SESSION_ID].turn_count == 1
    assert (OTHER_SESSION_ID, 1) in database.turns


def test_append_turn_keeps_the_latest_activity_time_when_turns_arrive_late() -> None:
    store, database = build_store()
    store.append_turn(SESSION_ID, build_turn(2))
    store.append_turn(SESSION_ID, build_turn(1))
    assert database.sessions[SESSION_ID].last_active_at == build_turn(2).asked_at


def test_append_turn_stores_the_question_with_secrets_and_emails_masked() -> None:
    database = FakeSessionDatabase()
    store = PostgresSessionStore(database, TraceTextMasker([]).mask_text)
    question = "a@b.com 이 api_key=abcdef123 로 묻는다"
    turn = build_turn(1, question=question)
    store.append_turn(SESSION_ID, turn)
    stored_question = database.turns[(SESSION_ID, 1)].turn
    assert isinstance(stored_question, dict)
    assert stored_question["question"] == "[EMAIL] 이 api_key=*** 로 묻는다"
    assert stored_question["answer"] == turn.answer


def test_append_turn_masks_values_the_masker_knows_as_secrets() -> None:
    database = FakeSessionDatabase()
    store = PostgresSessionStore(
        database, TraceTextMasker(["known-credential"]).mask_text
    )
    store.append_turn(SESSION_ID, build_turn(1, question="known-credential 입니다"))
    stored_turn = database.turns[(SESSION_ID, 1)].turn
    assert isinstance(stored_turn, dict)
    assert stored_turn["question"] == "*** 입니다"


def test_append_turn_does_not_change_the_turn_it_was_given() -> None:
    database = FakeSessionDatabase()
    store = PostgresSessionStore(database, TraceTextMasker([]).mask_text)
    turn = build_turn(1, question="a@b.com")
    store.append_turn(SESSION_ID, turn)
    assert turn.question == "a@b.com"


@pytest.mark.parametrize(
    "session_id",
    ["short", "has space!", "a" * 129, "한글세션아이디입니다", "session-0001\n"],
)
def test_append_turn_rejects_a_malformed_session_id_before_any_database_call(
    session_id: str,
) -> None:
    store, database = build_store()
    with pytest.raises(SessionIdInvalidError):
        store.append_turn(session_id, build_turn(1))
    assert database.connection_count == 0


async def test_get_session_returns_none_for_a_session_never_written() -> None:
    store, _ = build_store()
    assert await store.get_session(SESSION_ID, DEFAULT_PAGE_LIMIT) is None


async def test_get_session_returns_turns_from_oldest_to_newest() -> None:
    store, _ = build_store()
    turns = append_turns(store, THREE_TURNS)
    session_info = await store.get_session(SESSION_ID, DEFAULT_PAGE_LIMIT)
    assert session_info is not None
    assert session_info.turns == turns
    assert session_info.turn_count == THREE_TURNS


async def test_get_session_reports_times_and_no_expiry() -> None:
    store, _ = build_store()
    append_turns(store, TWO_TURNS)
    session_info = await store.get_session(SESSION_ID, DEFAULT_PAGE_LIMIT)
    assert session_info is not None
    assert session_info.session_id == SESSION_ID
    assert session_info.created_at == build_turn(1).asked_at
    assert session_info.last_active_at == build_turn(2).asked_at
    assert session_info.expires_at is None


async def test_get_session_with_limit_returns_only_the_latest_turns_in_order() -> None:
    store, _ = build_store()
    turns = append_turns(store, THREE_TURNS)
    session_info = await store.get_session(SESSION_ID, TWO_TURNS)
    assert session_info is not None
    assert session_info.turns == turns[1:]
    assert session_info.turn_count == THREE_TURNS


async def test_get_session_with_limit_one_returns_the_newest_turn_and_full_count() -> (
    None
):
    store, _ = build_store()
    turns = append_turns(store, TWO_TURNS)
    session_info = await store.get_session(SESSION_ID, 1)
    assert session_info is not None
    assert session_info.turns == [turns[-1]]
    assert session_info.turn_count == TWO_TURNS


@pytest.mark.parametrize("limit", [0, -5])
async def test_get_session_with_non_positive_limit_returns_no_turns(limit: int) -> None:
    store, database = build_store()
    append_turns(store, TWO_TURNS)
    session_info = await store.get_session(SESSION_ID, limit)
    assert session_info is not None
    assert session_info.turns == []
    assert session_info.turn_count == TWO_TURNS
    [select] = database.list_statements_for(SELECT_SESSION_WITH_LATEST_TURNS)
    assert select.params == (0, SESSION_ID)


async def test_get_session_sends_limit_and_session_id_to_the_select() -> None:
    store, database = build_store()
    append_turns(store, 1)
    await store.get_session(SESSION_ID, TWO_TURNS)
    [select] = database.list_statements_for(SELECT_SESSION_WITH_LATEST_TURNS)
    assert select.params == (TWO_TURNS, SESSION_ID)


async def test_get_session_keeps_every_turn_status() -> None:
    store, _ = build_store()
    statuses = [
        AnswerStatus.ANSWERED,
        AnswerStatus.ABSTAINED,
        AnswerStatus.NEEDS_CLARIFICATION,
    ]
    for number, status in enumerate(statuses, start=1):
        store.append_turn(SESSION_ID, build_turn(number, status=status))
    session_info = await store.get_session(SESSION_ID, DEFAULT_PAGE_LIMIT)
    assert session_info is not None
    assert [turn.status for turn in session_info.turns] == statuses


async def test_get_session_does_not_return_another_sessions_turns() -> None:
    store, _ = build_store()
    append_turns(store, TWO_TURNS)
    append_turns(store, 1, OTHER_SESSION_ID)
    session_info = await store.get_session(OTHER_SESSION_ID, DEFAULT_PAGE_LIMIT)
    assert session_info is not None
    assert session_info.turn_count == 1


@pytest.mark.parametrize("session_id", ["short", "has space!", "a" * 129])
async def test_get_session_rejects_a_malformed_session_id_before_any_database_call(
    session_id: str,
) -> None:
    store, database = build_store()
    with pytest.raises(SessionIdInvalidError):
        await store.get_session(session_id, DEFAULT_PAGE_LIMIT)
    assert database.connection_count == 0


async def test_get_session_reads_the_masked_question_back() -> None:
    database = FakeSessionDatabase()
    store = PostgresSessionStore(database, TraceTextMasker([]).mask_text)
    store.append_turn(SESSION_ID, build_turn(1, question="a@b.com 에게 묻는다"))
    session_info = await store.get_session(SESSION_ID, DEFAULT_PAGE_LIMIT)
    assert session_info is not None
    assert session_info.turns[0].question == "[EMAIL] 에게 묻는다"


async def test_get_session_returns_timezone_aware_datetimes() -> None:
    store, _ = build_store()
    append_turns(store, 1)
    session_info = await store.get_session(SESSION_ID, DEFAULT_PAGE_LIMIT)
    assert session_info is not None
    assert session_info.created_at.tzinfo is not None
    assert session_info.turns[0].asked_at == build_turn(1).asked_at
    assert session_info.turns[0].asked_at.tzinfo == UTC


def test_sql_statements_keep_the_shape_the_concurrency_guarantee_depends_on() -> None:
    assert "ON CONFLICT (session_id) DO UPDATE" in UPSERT_SESSION_AND_COUNT_TURN
    assert "turn_count + 1" in UPSERT_SESSION_AND_COUNT_TURN
    assert "RETURNING turn_count" in UPSERT_SESSION_AND_COUNT_TURN
    assert "%s::jsonb" in INSERT_TURN
    assert "ORDER BY seq DESC" in SELECT_SESSION_WITH_LATEST_TURNS
    assert "LIMIT %s" in SELECT_SESSION_WITH_LATEST_TURNS
    assert "ORDER BY t.seq ASC" in SELECT_SESSION_WITH_LATEST_TURNS
    assert "PRIMARY KEY (session_id, seq)" in CREATE_TURNS_TABLE
    assert "PRIMARY KEY" in CREATE_SESSIONS_TABLE


def test_sql_statements_use_the_kant4_table_prefix() -> None:
    for statement in (
        CREATE_SESSIONS_TABLE,
        CREATE_TURNS_TABLE,
        UPSERT_SESSION_AND_COUNT_TURN,
        INSERT_TURN,
        SELECT_SESSION_WITH_LATEST_TURNS,
    ):
        assert "kant4_session" in statement
