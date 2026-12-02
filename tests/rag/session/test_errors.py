import logging

import psycopg
import pytest

from kant4.rag.session import (
    SessionDatabaseConnectionError,
    SessionHistoryReadError,
    SessionIdInvalidError,
    SessionSchemaCreationError,
    SessionStoreError,
    SessionTurnAppendError,
    SessionTurnPayloadError,
    wrap_session_errors,
)
from kant4.rag.session.errors import (
    NO_SESSION_ID,
    SESSION_ID_PREFIX_LENGTH,
    abbreviate_session_id,
    build_failure_message,
    build_logged_error,
    describe_cause,
)
from kant4.shared_model.errors import ContractError, InvalidInputError
from kant4.shared_model.types import ErrorCode

ACTION_NAME = "append_session_turn"
SESSION_ID = "session-0001"
STORE_ERROR_TYPES: list[type[SessionStoreError]] = [
    SessionDatabaseConnectionError,
    SessionSchemaCreationError,
    SessionTurnAppendError,
    SessionHistoryReadError,
    SessionTurnPayloadError,
]


@pytest.mark.parametrize("error_type", STORE_ERROR_TYPES)
def test_store_errors_are_contract_errors_that_map_to_internal(
    error_type: type[SessionStoreError],
) -> None:
    assert issubclass(error_type, SessionStoreError)
    assert issubclass(error_type, ContractError)
    assert error_type("메시지").code is ErrorCode.INTERNAL


def test_session_id_invalid_error_maps_to_invalid_input() -> None:
    assert issubclass(SessionIdInvalidError, InvalidInputError)
    assert SessionIdInvalidError("메시지").code is ErrorCode.INVALID_INPUT


def test_abbreviate_session_id_keeps_only_the_first_characters() -> None:
    assert abbreviate_session_id(SESSION_ID) == SESSION_ID[:SESSION_ID_PREFIX_LENGTH]
    assert SESSION_ID not in abbreviate_session_id(SESSION_ID)


def test_abbreviate_session_id_uses_a_placeholder_without_an_id() -> None:
    assert abbreviate_session_id(None) == NO_SESSION_ID


def test_describe_cause_reports_only_the_class_name() -> None:
    assert describe_cause(RuntimeError("secret detail")) == "RuntimeError"


def test_describe_cause_adds_the_sqlstate_of_a_database_error() -> None:
    assert (
        describe_cause(psycopg.errors.QueryCanceled("canceled"))
        == "QueryCanceled(sqlstate=57014)"
    )


def test_describe_cause_reports_none_without_a_cause() -> None:
    assert describe_cause(None) == "none"


def test_wrap_session_errors_passes_through_when_nothing_fails() -> None:
    executed_steps: list[str] = []
    with wrap_session_errors(SessionTurnAppendError, ACTION_NAME, SESSION_ID):
        executed_steps.append("done")
    assert executed_steps == ["done"]


def test_wrap_session_errors_translates_a_library_error_and_keeps_the_cause() -> None:
    library_error = RuntimeError("driver exploded")
    with (
        pytest.raises(SessionTurnAppendError) as raised,
        wrap_session_errors(SessionTurnAppendError, ACTION_NAME, SESSION_ID),
    ):
        raise library_error
    assert raised.value.__cause__ is library_error


def test_wrap_session_errors_message_names_the_action_and_the_next_place_to_look() -> (
    None
):
    with (
        pytest.raises(SessionTurnAppendError) as raised,
        wrap_session_errors(SessionTurnAppendError, ACTION_NAME, SESSION_ID),
    ):
        raise OSError("connection refused")
    assert ACTION_NAME in raised.value.message
    assert "DATABASE_URL" in raised.value.message
    assert "connection refused" not in raised.value.message


def test_wrap_session_errors_leaves_contract_errors_untouched_and_unlogged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    contract_error = SessionDatabaseConnectionError("이미 이름 있는 오류")
    caplog.set_level(logging.WARNING)
    with (
        pytest.raises(SessionDatabaseConnectionError) as raised,
        wrap_session_errors(SessionTurnAppendError, ACTION_NAME, SESSION_ID),
    ):
        raise contract_error
    assert raised.value is contract_error
    assert caplog.records == []


def test_wrap_session_errors_does_not_swallow_keyboard_interrupt() -> None:
    with (
        pytest.raises(KeyboardInterrupt),
        wrap_session_errors(SessionTurnAppendError, ACTION_NAME, SESSION_ID),
    ):
        raise KeyboardInterrupt


def test_wrap_session_errors_logs_action_error_class_and_short_session_id(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    with (
        pytest.raises(SessionTurnAppendError),
        wrap_session_errors(SessionTurnAppendError, ACTION_NAME, SESSION_ID),
    ):
        raise OSError("connection refused")
    assert [record.levelno for record in caplog.records] == [logging.WARNING]
    message = caplog.records[0].getMessage()
    assert f"action={ACTION_NAME}" in message
    assert "error=SessionTurnAppendError" in message
    assert f"session={SESSION_ID[:SESSION_ID_PREFIX_LENGTH]}" in message
    assert SESSION_ID not in message
    assert "cause=OSError" in message


def test_wrap_session_errors_never_logs_the_cause_message_or_a_traceback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    with (
        pytest.raises(SessionTurnAppendError),
        wrap_session_errors(SessionTurnAppendError, ACTION_NAME, None),
    ):
        raise OSError("postgresql://kant4:hunter2-credential@postgres:5432/kant4")
    assert "hunter2-credential" not in caplog.text
    assert caplog.records[0].exc_info is None
    assert "session=-" in caplog.records[0].getMessage()


def test_build_failure_message_names_the_action_and_the_settings_to_check() -> None:
    message = build_failure_message(ACTION_NAME)
    assert ACTION_NAME in message
    assert "DATABASE_URL" in message


def test_build_logged_error_returns_the_error_and_logs_it_without_a_cause(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    error = build_logged_error(
        SessionIdInvalidError, ACTION_NAME, SESSION_ID, "세션 ID 가 이상하다"
    )
    assert isinstance(error, SessionIdInvalidError)
    assert error.message == "세션 ID 가 이상하다"
    message = caplog.records[0].getMessage()
    assert "error=SessionIdInvalidError" in message
    assert "cause=none" in message
