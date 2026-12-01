from http import HTTPStatus

import pytest

from kant4.app.api.factory import assemble_api_app
from kant4.app.api.readiness import build_unready_readiness
from kant4.app.api.routers.session import (
    SESSION_NOT_FOUND_MESSAGE,
    build_session_not_found_error,
)
from kant4.app.request_context import RequestContextFactory
from kant4.observability import NoopTraceRecorder
from kant4.shared_model.types import ApiError, ErrorCode
from kant4.util import Settings
from tests.app.api.client import ApiTestClient

VALID_SESSION_ID = "session-0001"


def build_client() -> ApiTestClient:
    return ApiTestClient(
        assemble_api_app(
            build_unready_readiness(Settings()),
            RequestContextFactory(NoopTraceRecorder()),
        )
    )


def test_build_session_not_found_error_carries_code_and_message() -> None:
    error = build_session_not_found_error()
    assert error.error_code is ErrorCode.SESSION_NOT_FOUND
    assert error.message == SESSION_NOT_FOUND_MESSAGE == "세션을 찾을 수 없습니다."


def test_get_session_info_always_answers_404_with_session_not_found() -> None:
    response = build_client().get(f"/session/{VALID_SESSION_ID}")
    assert response.status_code == HTTPStatus.NOT_FOUND
    assert response.json() == {
        "error_code": "session_not_found",
        "message": "세션을 찾을 수 없습니다.",
    }
    assert ApiError.model_validate_json(response.text) == (
        build_session_not_found_error()
    )


@pytest.mark.parametrize("limit", [1, 20, 100])
def test_get_session_info_accepts_limit_inside_the_range(limit: int) -> None:
    response = build_client().get(
        f"/session/{VALID_SESSION_ID}", params={"limit": limit}
    )
    assert response.status_code == HTTPStatus.NOT_FOUND


@pytest.mark.parametrize("limit", [0, 101, -1])
def test_get_session_info_rejects_limit_outside_the_range_with_422(limit: int) -> None:
    response = build_client().get(
        f"/session/{VALID_SESSION_ID}", params={"limit": limit}
    )
    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY


@pytest.mark.parametrize("session_id", ["short", "has space!", "a" * 129])
def test_get_session_info_rejects_malformed_session_id_with_422(
    session_id: str,
) -> None:
    response = build_client().get(f"/session/{session_id}")
    assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY
