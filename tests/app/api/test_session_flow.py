import logging
from http import HTTPStatus

import pytest
from pydantic import SecretStr

from kant4.app.api.factory import create_api_app
from kant4.shared_model.types import (
    AnswerStatus,
    ApiError,
    ErrorCode,
    QueryResponse,
    SessionInfo,
)
from kant4.util import SessionSettings, SessionStoreKind, Settings
from tests.app.api.client import ApiTestClient
from tests.app.builders import install_chat_transport
from tests.model_client.failing_transports import TimeoutChatTransport
from tests.rag.builders import SAMPLE_QUESTION
from tests.rag.session.builders import LEAKED_CREDENTIAL, LEAKED_DATABASE_URL
from tests.rag.session.fakes import FakeSessionDatabase

USER_QUERY_PATH = "/userquery"
SESSION_ID = "session-flow-0001"
SESSION_PATH = f"/session/{SESSION_ID}"
EMAIL_QUESTION = "a@b.com 에게 가나전자 주식 소각 예정일을 알려 주세요"
TWO_TURNS = 2


def enable_postgres_session_store(settings: Settings) -> Settings:
    return settings.model_copy(
        update={
            "session": SessionSettings(
                store=SessionStoreKind.POSTGRES,
                database_url=SecretStr(LEAKED_DATABASE_URL),
            )
        }
    )


def ask_question(
    client: ApiTestClient,
    question: str = SAMPLE_QUESTION,
    session_id: str | None = None,
) -> tuple[int, QueryResponse]:
    http_response = client.post(
        USER_QUERY_PATH, {"question": question, "session_id": session_id}
    )
    return http_response.status_code, QueryResponse.model_validate_json(
        http_response.text
    )


def read_session(client: ApiTestClient, limit: int | None = None) -> SessionInfo:
    params = {} if limit is None else {"limit": limit}
    http_response = client.get(SESSION_PATH, params=params)
    assert http_response.status_code == HTTPStatus.OK
    return SessionInfo.model_validate_json(http_response.text)


def test_two_questions_of_one_session_are_returned_oldest_first_with_the_count(
    indexed_settings: Settings, fake_session_database: FakeSessionDatabase
) -> None:
    client = ApiTestClient(
        create_api_app(enable_postgres_session_store(indexed_settings))
    )
    first_status, first_response = ask_question(client, session_id=SESSION_ID)
    second_status, second_response = ask_question(client, session_id=SESSION_ID)
    assert (first_status, second_status) == (HTTPStatus.OK, HTTPStatus.OK)
    session_info = read_session(client)
    assert session_info.turn_count == TWO_TURNS
    assert [turn.request_id for turn in session_info.turns] == [
        first_response.request_id,
        second_response.request_id,
    ]
    assert session_info.turns[0].answer == first_response.answer
    assert session_info.turns[0].citations == first_response.citations
    assert session_info.expires_at is None


def test_limit_returns_the_newest_turn_and_keeps_the_full_count(
    indexed_settings: Settings, fake_session_database: FakeSessionDatabase
) -> None:
    client = ApiTestClient(
        create_api_app(enable_postgres_session_store(indexed_settings))
    )
    ask_question(client, session_id=SESSION_ID)
    _, second_response = ask_question(client, session_id=SESSION_ID)
    session_info = read_session(client, limit=1)
    assert session_info.turn_count == TWO_TURNS
    assert [turn.request_id for turn in session_info.turns] == [
        second_response.request_id
    ]


def test_an_unknown_session_answers_404_session_not_found(
    indexed_settings: Settings, fake_session_database: FakeSessionDatabase
) -> None:
    client = ApiTestClient(
        create_api_app(enable_postgres_session_store(indexed_settings))
    )
    http_response = client.get(SESSION_PATH)
    assert http_response.status_code == HTTPStatus.NOT_FOUND
    assert ApiError.model_validate_json(http_response.text).error_code is (
        ErrorCode.SESSION_NOT_FOUND
    )


def test_the_question_is_stored_with_the_email_masked(
    indexed_settings: Settings, fake_session_database: FakeSessionDatabase
) -> None:
    client = ApiTestClient(
        create_api_app(enable_postgres_session_store(indexed_settings))
    )
    ask_question(client, question=EMAIL_QUESTION, session_id=SESSION_ID)
    [turn] = read_session(client).turns
    assert "a@b.com" not in turn.question
    assert turn.question.startswith("[EMAIL]")


def test_a_question_without_a_session_id_is_not_recorded(
    indexed_settings: Settings, fake_session_database: FakeSessionDatabase
) -> None:
    client = ApiTestClient(
        create_api_app(enable_postgres_session_store(indexed_settings))
    )
    status_code, _ = ask_question(client)
    assert status_code == HTTPStatus.OK
    assert fake_session_database.sessions == {}


def test_an_error_response_is_not_recorded(
    indexed_settings: Settings,
    fake_session_database: FakeSessionDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_chat_transport(monkeypatch, TimeoutChatTransport())
    client = ApiTestClient(
        create_api_app(enable_postgres_session_store(indexed_settings))
    )
    status_code, response = ask_question(client, session_id=SESSION_ID)
    assert status_code == HTTPStatus.GATEWAY_TIMEOUT
    assert response.status is AnswerStatus.ERROR
    assert fake_session_database.sessions == {}
    assert client.get(SESSION_PATH).status_code == HTTPStatus.NOT_FOUND


def test_session_lookup_works_while_the_index_is_not_ready(
    app_settings: Settings, fake_session_database: FakeSessionDatabase
) -> None:
    client = ApiTestClient(create_api_app(enable_postgres_session_store(app_settings)))
    status_code, _ = ask_question(client, session_id=SESSION_ID)
    assert status_code == HTTPStatus.SERVICE_UNAVAILABLE
    assert client.get(SESSION_PATH).status_code == HTTPStatus.NOT_FOUND


def test_a_database_outage_leaves_the_answer_untouched_and_fails_the_lookup_with_503(
    indexed_settings: Settings,
    fake_session_database: FakeSessionDatabase,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    client = ApiTestClient(
        create_api_app(enable_postgres_session_store(indexed_settings))
    )
    fake_session_database.connection_failure = OSError(LEAKED_DATABASE_URL)
    status_code, response = ask_question(client, session_id=SESSION_ID)
    assert status_code == HTTPStatus.OK
    assert response.status is AnswerStatus.ANSWERED
    lookup = client.get(SESSION_PATH)
    assert lookup.status_code == HTTPStatus.SERVICE_UNAVAILABLE
    assert ApiError.model_validate_json(lookup.text).error_code is ErrorCode.INTERNAL
    assert "action=record_session_turn" in caplog.text
    assert "action=read_session_history" in caplog.text
    assert "error=SessionSchemaCreationError" in caplog.text
    assert LEAKED_CREDENTIAL not in caplog.text
    assert SAMPLE_QUESTION not in caplog.text


def test_recording_and_lookup_work_again_once_the_database_is_back(
    indexed_settings: Settings, fake_session_database: FakeSessionDatabase
) -> None:
    client = ApiTestClient(
        create_api_app(enable_postgres_session_store(indexed_settings))
    )
    fake_session_database.connection_failure = OSError("database is down")
    ask_question(client, session_id=SESSION_ID)
    fake_session_database.connection_failure = None
    ask_question(client, session_id=SESSION_ID)
    assert read_session(client).turn_count == 1


def test_no_session_store_by_default_keeps_the_lookup_at_404(
    indexed_settings: Settings,
) -> None:
    client = ApiTestClient(create_api_app(indexed_settings))
    status_code, _ = ask_question(client, session_id=SESSION_ID)
    assert status_code == HTTPStatus.OK
    assert client.get(SESSION_PATH).status_code == HTTPStatus.NOT_FOUND
