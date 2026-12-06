import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass

from kant4.rag.answering.company_detection import CompanyDetector
from kant4.rag.answering.follow_up import FollowUpQueryRequest
from kant4.rag.answering.messages import find_error_answer
from kant4.rag.answering.trace_closing import close_request_trace_without_raising
from kant4.rag.prompting import PROMPT_VERSION
from kant4.rag.prompting.instructions import COMPANY_NAME_CLARIFICATION_MESSAGE
from kant4.rag.session import SESSION_CACHE_TURN_LIMIT
from kant4.shared_model.errors import ContractError
from kant4.shared_model.interfaces import AnswerService, SessionService, TraceRecorder
from kant4.shared_model.types import (
    AnswerStatus,
    ErrorCode,
    ModelRef,
    QAResult,
    QueryMeta,
    QueryRequest,
    QueryResponse,
    RequestContext,
    RetrievalMode,
    SessionTurn,
)

FIND_PENDING_QUESTION_ACTION = "find_pending_clarification"
MILLISECONDS_PER_SECOND = 1000.0

logger = logging.getLogger(__name__)


def check_clarification_turn(turn: SessionTurn) -> bool:
    return (
        turn.status is AnswerStatus.NEEDS_CLARIFICATION
        and turn.answer == COMPANY_NAME_CLARIFICATION_MESSAGE
    )


def read_pending_question(turns: Sequence[SessionTurn]) -> str | None:
    pending_question: str | None = None
    for turn in reversed(turns):
        if not check_clarification_turn(turn):
            break
        pending_question = turn.question
    return pending_question


@dataclass(frozen=True)
class ClarificationMetaBasis:
    model_ref: ModelRef
    default_retrieval_mode: RetrievalMode


class CompanyClarifyingAnswerService:
    def __init__(
        self,
        answer_service: AnswerService,
        company_detector: CompanyDetector,
        session_reader: SessionService,
        trace_recorder: TraceRecorder,
        meta_basis: ClarificationMetaBasis,
    ) -> None:
        self._answer_service = answer_service
        self._company_detector = company_detector
        self._session_reader = session_reader
        self._trace_recorder = trace_recorder
        self._meta_basis = meta_basis

    async def answer_question(
        self, request: QueryRequest, ctx: RequestContext
    ) -> QAResult:
        started_at = time.perf_counter()
        try:
            next_request = await self._choose_next_request(request)
        except ContractError as error:
            logger.warning(
                "회사 판정 실패 request_id=%s error_code=%s",
                ctx.request_id,
                error.code.value,
            )
            return self._build_error_result(request, ctx, started_at, error.code)
        except Exception:
            logger.exception(
                "예상하지 못한 회사 판정 오류 request_id=%s", ctx.request_id
            )
            return self._build_error_result(
                request, ctx, started_at, ErrorCode.INTERNAL
            )
        except BaseException:
            self._close_trace(request, ctx, started_at)
            raise
        if next_request is None:
            return self._build_clarification_result(request, ctx, started_at)
        return await self._answer_service.answer_question(next_request, ctx)

    async def _choose_next_request(self, request: QueryRequest) -> QueryRequest | None:
        if not await self._company_detector.check_company_mentioned(request.question):
            return None
        pending_question = await self._find_pending_question(request.session_id)
        if pending_question is None:
            return request
        return FollowUpQueryRequest(
            question=request.question,
            retrieval_mode=request.retrieval_mode,
            session_id=request.session_id,
            pending_question=pending_question,
        )

    async def _find_pending_question(self, session_id: str | None) -> str | None:
        if session_id is None:
            return None
        try:
            session_info = await self._session_reader.get_session(
                session_id, SESSION_CACHE_TURN_LIMIT
            )
        except ContractError as error:
            logger.warning(
                "세션 읽기 실패 action=%s error=%s",
                FIND_PENDING_QUESTION_ACTION,
                type(error).__name__,
            )
            return None
        except Exception as error:
            logger.exception(
                "예상하지 못한 세션 읽기 오류 action=%s error=%s",
                FIND_PENDING_QUESTION_ACTION,
                type(error).__name__,
            )
            return None
        if session_info is None:
            return None
        return read_pending_question(session_info.turns)

    def _build_clarification_result(
        self, request: QueryRequest, ctx: RequestContext, started_at: float
    ) -> QAResult:
        meta = self._close_trace(request, ctx, started_at)
        response = QueryResponse(
            request_id=ctx.request_id,
            status=AnswerStatus.NEEDS_CLARIFICATION,
            answer=COMPANY_NAME_CLARIFICATION_MESSAGE,
            meta=meta,
        )
        return QAResult(response=response)

    def _build_error_result(
        self,
        request: QueryRequest,
        ctx: RequestContext,
        started_at: float,
        error_code: ErrorCode,
    ) -> QAResult:
        self._trace_recorder.record_failure(ctx.trace_id, error_code)
        meta = self._close_trace(request, ctx, started_at)
        response = QueryResponse(
            request_id=ctx.request_id,
            status=AnswerStatus.ERROR,
            answer=find_error_answer(error_code),
            error_code=error_code,
            meta=meta,
        )
        return QAResult(response=response)

    def _close_trace(
        self, request: QueryRequest, ctx: RequestContext, started_at: float
    ) -> QueryMeta:
        model_ref = self._meta_basis.model_ref
        meta = QueryMeta(
            retrieval_mode=request.retrieval_mode
            or self._meta_basis.default_retrieval_mode,
            latency_ms=(time.perf_counter() - started_at) * MILLISECONDS_PER_SECOND,
            trace_id=ctx.trace_id,
            model_name=model_ref.model_name,
            model_role=model_ref.role,
            adapter_commit_sha=model_ref.adapter_commit_sha,
            prompt_version=PROMPT_VERSION,
        )
        close_request_trace_without_raising(self._trace_recorder, ctx.trace_id, meta)
        return meta
