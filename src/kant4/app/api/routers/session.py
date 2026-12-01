from typing import Annotated

from fastapi import APIRouter, Query
from fastapi import Path as PathParameter
from fastapi.responses import JSONResponse

from kant4.app.api.error_status import HTTP_SESSION_NOT_FOUND
from kant4.app.api.paths import (
    PATH_SESSION,
    SESSION_DEFAULT_LIMIT,
    SESSION_MAX_LIMIT,
    SESSION_MIN_LIMIT,
)
from kant4.shared_model.types import (
    SESSION_ID_PATTERN,
    ApiError,
    ErrorCode,
    SessionInfo,
)

SESSION_NOT_FOUND_MESSAGE = "세션을 찾을 수 없습니다."


def build_session_not_found_error() -> ApiError:
    return ApiError(
        error_code=ErrorCode.SESSION_NOT_FOUND, message=SESSION_NOT_FOUND_MESSAGE
    )


def build_session_router() -> APIRouter:
    router = APIRouter()

    @router.get(
        PATH_SESSION,
        response_model=SessionInfo,
        responses={
            HTTP_SESSION_NOT_FOUND: {
                "model": ApiError,
                "description": "session_not_found",
            }
        },
        summary="세션 이력을 조회한다 (아직 구현되지 않아 항상 404)",
    )
    async def get_session_info(
        session_id: Annotated[str, PathParameter(pattern=SESSION_ID_PATTERN)],
        limit: Annotated[
            int, Query(ge=SESSION_MIN_LIMIT, le=SESSION_MAX_LIMIT)
        ] = SESSION_DEFAULT_LIMIT,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=HTTP_SESSION_NOT_FOUND,
            content=build_session_not_found_error().model_dump(mode="json"),
        )

    return router
