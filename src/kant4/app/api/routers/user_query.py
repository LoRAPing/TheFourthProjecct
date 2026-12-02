from fastapi import APIRouter
from fastapi.responses import JSONResponse

from kant4.app.api.error_status import (
    LISTED_ERROR_HTTP_STATUSES,
    find_response_status_code,
)
from kant4.app.api.paths import PATH_USER_QUERY
from kant4.app.api.user_query_handler import UserQueryHandler
from kant4.shared_model.types import QueryRequest, QueryResponse


def build_query_json_response(response: QueryResponse) -> JSONResponse:
    return JSONResponse(
        status_code=find_response_status_code(response),
        content=response.model_dump(mode="json"),
    )


def build_user_query_router(handler: UserQueryHandler) -> APIRouter:
    router = APIRouter()

    @router.post(
        PATH_USER_QUERY,
        response_model=QueryResponse,
        responses={
            status_code: {"model": QueryResponse, "description": "status=error"}
            for status_code in LISTED_ERROR_HTTP_STATUSES
        },
        summary="질문 한 건에 근거 문서를 붙여 답한다",
    )
    async def answer_user_query(body: QueryRequest) -> JSONResponse:
        return build_query_json_response(await handler.answer_user_query(body))

    return router
