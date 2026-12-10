import logging
from http import HTTPStatus

import pytest

from kant4.app.api.factory import assemble_api_app
from kant4.app.api.readiness import build_unready_readiness
from kant4.app.api.routers.session import (
    SESSION_NOT_FOUND_MESSAGE,
    SESSION_READ_FAILED_MESSAGE,
    build_session_not_found_error,
    build_session_read_failed_error,
)
from kant4.app.request_context import RequestContextFactory
from kant4.observability import NoopTraceRecorder
from kant4.rag.session import (
    NoSessionStore,
    SessionDatabaseConnectionError,
    SessionHistoryReadError,
    SessionTurnPayloadError,
)
from kant4.shared_model.errors import ContractError
from kant4.shared_model.interfaces import SessionService
from kant4.shared_model.types import (
    ApiError,
    ErrorCode,
    HealthResponse,
    SessionInfo,
)
from kant4.util import Settings
from tests.app.api.client import ApiTestClient
from tests.rag.session.builders import FIRST_ASKED_AT, build_turn

VALID_SESSION_ID = "session-0001"
DEFAULT_LIMIT = 20
TURN_COUNT = 3
INTERNAL_DETAIL = "internal-detail-4321"


class StubSessionService:
    def __init__(
        self,
        session_info: SessionInfo | None = None,
        failure: Exception | None = None,
    ) -> None:
        self._session_info = session_info
        self._failure = failure
        self.requests: list[tuple[str, int]] = []

    async def get_session(self, session_id: str, limit: int) -> SessionInfo | None:
        self.requests.append((session_id, limit))
        if self._failure is not None:
            raise self._failure
        return self._session_info


def build_session_info() -> SessionInfo:
    return SessionInfo(
        session_id=VALID_SESSION_ID,
        created_at=FIRST_ASKED_AT,
        last_active_at=build_turn(2).asked_at,
        turn_count=TURN_COUNT,
        turns=[build_turn(2), build_turn(3)],
    )


def build_client(session_service: SessionService) -> ApiTestClient:
    return ApiTestClient(
        assemble_api_app(
            build_unready_readiness(Settings()),
            RequestContextFactory(NoopTraceRecorder()),
            session_service,
        )
    )


def test_build_session_not_found_error_carries_code_and_message() -> None:
    error = build_session_not_found_error()
    assert error.error_code is ErrorCode.SESSION_NOT_FOUND
    assert error.message == SESSION_NOT_FOUND_MESSAGE == "세션을 찾을 수 없습니다."


def test_build_session_read_failed_error_carries_internal_code_and_korean_message() -> (
    None
):
    error = build_session_read_failed_error()
    assert error.error_code is ErrorCode.INTERNAL
    assert error.message == SESSION_READ_FAILED_MESSAGE
    assert "세션 이력" in error.message


def test_get_session_info_answers_200_with_the_recorded_history() -> None:
    session_info = build_session_info()
    response = build_client(StubSessionService(session_info)).get(
        f"/session/{VALID_SESSION_ID}"
    )
    assert response.status_code == HTTPStatus.OK
    assert SessionInfo.model_validate_json(response.text) == session_info


def test_get_session_info_keeps_turn_order_and_the_full_turn_count() -> None:
    response = build_client(StubSessionService(build_session_info())).get(
        f"/session/{VALID_SESSION_ID}"
    )
    body = SessionInfo.model_validate_json(response.text)
    assert [turn.request_id for turn in body.turns] == ["request-2", "request-3"]
    assert body.turn_count == TURN_COUNT
    assert body.expires_at is None


def test_get_session_info_asks_the_service_with_the_default_limit() -> None:
    service = StubSessionService(build_session_info())
    build_client(service).get(f"/session/{VALID_SESSION_ID}")
    assert service.requests == [(VALID_SESSION_ID, DEFAULT_LIMIT)]


@pytest.mark.parametrize("limit", [1, 20, 100])
def test_get_session_info_passes_a_limit_inside_the_range_to_the_service(
    limit: int,
) -> None:
    service = StubSessionService(build_session_info())
    response = build_client(service).get(
        f"/session/{VALID_SESSION_ID}", params={"limit": limit}
    )
    assert response.status_code == HTTPStatus.OK
    assert service.requests == [(VALID_SESSION_ID, limit)]


def test_get_session_info_answers_404_with_session_not_found_for_unknown_session() -> (
    None
):
    response = build_client(StubSessionService(None)).get(
        f"/session/{VALID_SESSION_ID}"
    )
    assert response.status_code == HTTPStatus.NOT_FOUND
    assert response.json() == {
        "error_code": "session_not_found",
        "message": "세션을 찾을 수 없습니다.",
    }
    assert ApiError.model_validate_json(response.text) == (
        build_session_not_found_error()
    )


def test_get_session_info_answers_404_when_no_session_store_is_configured() -> None:
    response = build_client(NoSessionStore()).get(f"/session/{VALID_SESSION_ID}")
    assert response.status_code == HTTPStatus.NOT_FOUND
    assert ApiError.model_validate_json(response.text) == (
        build_session_not_found_error()
    )


@pytest.mark.parametrize(
    "failure",
    [
        SessionHistoryReadError(INTERNAL_DETAIL),
        SessionDatabaseConnectionError(INTERNAL_DETAIL),
        SessionTurnPayloadError(INTERNAL_DETAIL),
        ContractError(INTERNAL_DETAIL),
    ],
    ids=lambda failure: type(failure).__name__,
)
def test_get_session_info_answers_503_with_an_internal_api_error_when_reading_fails(
    failure: Exception,
) -> None:
    response = build_client(StubSessionService(failure=failure)).get(
        f"/session/{VALID_SESSION_ID}"
    )
    assert response.status_code == HTTPStatus.SERVICE_UNAVAILABLE
    assert ApiError.model_validate_json(response.text) == (
        build_session_read_failed_error()
    )
    assert response.json()["error_code"] == "internal"
    assert INTERNAL_DETAIL not in response.text
    assert type(failure).__name__ not in response.text


def test_get_session_info_logs_the_failure_with_action_and_error_class(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    failure = SessionHistoryReadError(INTERNAL_DETAIL)
    build_client(StubSessionService(failure=failure)).get(
        f"/session/{VALID_SESSION_ID}"
    )
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == "kant4.app.api.routers.session"
    ]
    assert len(messages) == 1
    assert "action=read_session_history" in messages[0]
    assert "error=SessionHistoryReadError" in messages[0]
    assert f"session={VALID_SESSION_ID[:8]}" in messages[0]
    assert VALID_SESSION_ID not in caplog.text
    assert INTERNAL_DETAIL not in caplog.text


def test_get_session_info_works_while_the_index_is_not_ready() -> None:
    client = build_client(StubSessionService(build_session_info()))
    health = HealthResponse.model_validate_json(client.get("/health").text)
    assert not health.index_ready
    response = client.get(f"/session/{VALID_SESSION_ID}")
    assert response.status_code == HTTPStatus.OK


@pytest.mark.parametrize("limit", [0, 101, -1])
def test_get_session_info_rejects_limit_outside_the_range_with_422(limit: int) -> None:
    service = StubSessionService(build_session_info())
    response = build_client(service).get(
        f"/session/{VALID_SESSION_ID}", params={"limit": limit}
    )
    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY
    assert service.requests == []


@pytest.mark.parametrize("session_id", ["short", "has space!", "a" * 129])
def test_get_session_info_rejects_malformed_session_id_with_422(
    session_id: str,
) -> None:
    service = StubSessionService(build_session_info())
    response = build_client(service).get(f"/session/{session_id}")
    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY
    assert service.requests == []
