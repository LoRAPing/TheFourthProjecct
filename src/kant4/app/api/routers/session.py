import logging
from typing import Annotated

from fastapi import APIRouter, Query
from fastapi import Path as PathParameter
from fastapi.responses import JSONResponse

from kant4.app.api.error_status import (
    HTTP_OK,
    HTTP_SESSION_NOT_FOUND,
    HTTP_SESSION_READ_FAILED,
)
from kant4.app.api.paths import (
    PATH_SESSION,
    SESSION_DEFAULT_LIMIT,
    SESSION_MAX_LIMIT,
    SESSION_MIN_LIMIT,
)
from kant4.shared_model.errors import ContractError
from kant4.shared_model.interfaces import SessionService
from kant4.shared_model.types import (
    SESSION_ID_PATTERN,
    ApiError,
    ErrorCode,
    SessionInfo,
)

SESSION_NOT_FOUND_MESSAGE = "세션을 찾을 수 없습니다."
SESSION_READ_FAILED_MESSAGE = "세션 이력을 읽지 못했습니다. 잠시 뒤 다시 시도해 주세요."
READ_SESSION_ACTION = "read_session_history"
SESSION_ID_LOG_LENGTH = 8

logger = logging.getLogger(__name__)


def build_session_not_found_error() -> ApiError:
    return ApiError(
        error_code=ErrorCode.SESSION_NOT_FOUND, message=SESSION_NOT_FOUND_MESSAGE
    )


def build_session_read_failed_error() -> ApiError:
    return ApiError(error_code=ErrorCode.INTERNAL, message=SESSION_READ_FAILED_MESSAGE)


def build_error_json_response(status_code: int, error: ApiError) -> JSONResponse:
    return JSONResponse(status_code=status_code, content=error.model_dump(mode="json"))


def build_session_json_response(session_info: SessionInfo | None) -> JSONResponse:
    if session_info is None:
        return build_error_json_response(
            HTTP_SESSION_NOT_FOUND, build_session_not_found_error()
        )
    return JSONResponse(
        status_code=HTTP_OK, content=session_info.model_dump(mode="json")
    )


def build_session_router(session_service: SessionService) -> APIRouter:
    router = APIRouter()

    @router.get(
        PATH_SESSION,
        response_model=SessionInfo,
        responses={
            HTTP_SESSION_NOT_FOUND: {
                "model": ApiError,
                "description": "session_not_found",
            },
            HTTP_SESSION_READ_FAILED: {
                "model": ApiError,
                "description": "internal (세션 이력 저장소 조회 실패)",
            },
        },
        summary="세션 이력을 조회한다",
    )
    async def get_session_info(
        session_id: Annotated[str, PathParameter(pattern=SESSION_ID_PATTERN)],
        limit: Annotated[
            int, Query(ge=SESSION_MIN_LIMIT, le=SESSION_MAX_LIMIT)
        ] = SESSION_DEFAULT_LIMIT,
    ) -> JSONResponse:
        try:
            session_info = await session_service.get_session(session_id, limit)
        except ContractError as error:
            logger.warning(
                "세션 조회 실패 action=%s error=%s session=%s",
                READ_SESSION_ACTION,
                type(error).__name__,
                session_id[:SESSION_ID_LOG_LENGTH],
            )
            return build_error_json_response(
                HTTP_SESSION_READ_FAILED, build_session_read_failed_error()
            )
        return build_session_json_response(session_info)

    return router
