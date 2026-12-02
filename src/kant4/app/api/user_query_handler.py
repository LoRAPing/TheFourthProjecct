import logging

from kant4.app.api.readiness import ServiceReadiness
from kant4.app.request_context import RequestContextFactory, generate_request_id
from kant4.rag.answering.messages import find_error_answer, find_error_reason
from kant4.shared_model.types import (
    AnswerStatus,
    ErrorCode,
    QueryMeta,
    QueryRequest,
    QueryResponse,
)

logger = logging.getLogger(__name__)


def build_index_not_ready_response(
    request: QueryRequest, readiness: ServiceReadiness
) -> QueryResponse:
    return QueryResponse(
        request_id=generate_request_id(),
        status=AnswerStatus.ERROR,
        answer=find_error_answer(ErrorCode.INDEX_NOT_READY),
        reason=find_error_reason(ErrorCode.INDEX_NOT_READY),
        error_code=ErrorCode.INDEX_NOT_READY,
        meta=QueryMeta(
            retrieval_mode=request.retrieval_mode or readiness.default_retrieval_mode
        ),
    )


class UserQueryHandler:
    def __init__(
        self, readiness: ServiceReadiness, context_factory: RequestContextFactory
    ) -> None:
        self._readiness = readiness
        self._context_factory = context_factory

    async def answer_user_query(self, request: QueryRequest) -> QueryResponse:
        response = await self._build_response(request)
        logger.info(
            "질문 처리 request_id=%s status=%s error_code=%s",
            response.request_id,
            response.status.value,
            response.error_code,
        )
        return response

    async def _build_response(self, request: QueryRequest) -> QueryResponse:
        services = self._readiness.services
        if services is None:
            return build_index_not_ready_response(request, self._readiness)
        context = self._context_factory.open_request_context(request.question)
        result = await services.answer_service.answer_question(request, context)
        return result.response
