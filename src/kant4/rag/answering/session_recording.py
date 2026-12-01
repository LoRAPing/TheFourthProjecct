import asyncio
import logging
from collections.abc import Callable
from datetime import UTC, datetime

from kant4.rag.session import SessionRecorder
from kant4.shared_model.errors import ContractError
from kant4.shared_model.interfaces import AnswerService
from kant4.shared_model.types import (
    AnswerStatus,
    QAResult,
    QueryRequest,
    QueryResponse,
    RequestContext,
    SessionTurn,
)

RECORD_SESSION_TURN_ACTION = "record_session_turn"

logger = logging.getLogger(__name__)


def read_current_utc_datetime() -> datetime:
    return datetime.now(UTC)


def build_session_turn(
    request: QueryRequest, response: QueryResponse, asked_at: datetime
) -> SessionTurn:
    return SessionTurn(
        request_id=response.request_id,
        asked_at=asked_at,
        question=request.question,
        retrieval_mode=response.meta.retrieval_mode,
        status=response.status,
        answer=response.answer,
        citations=response.citations,
    )


class SessionRecordingAnswerService:
    def __init__(
        self,
        answer_service: AnswerService,
        session_recorder: SessionRecorder,
        read_clock: Callable[[], datetime] = read_current_utc_datetime,
    ) -> None:
        self._answer_service = answer_service
        self._session_recorder = session_recorder
        self._read_clock = read_clock

    async def answer_question(
        self, request: QueryRequest, ctx: RequestContext
    ) -> QAResult:
        asked_at = self._read_clock()
        result = await self._answer_service.answer_question(request, ctx)
        session_id = request.session_id
        if session_id is not None and result.response.status is not AnswerStatus.ERROR:
            await self._record_turn(
                session_id, build_session_turn(request, result.response, asked_at)
            )
        return result

    async def _record_turn(self, session_id: str, turn: SessionTurn) -> None:
        try:
            await asyncio.to_thread(
                self._session_recorder.append_turn, session_id, turn
            )
        except ContractError as error:
            logger.warning(
                "세션 기록 실패 action=%s error=%s request_id=%s",
                RECORD_SESSION_TURN_ACTION,
                type(error).__name__,
                turn.request_id,
            )
        except Exception as error:
            logger.exception(
                "예상하지 못한 세션 기록 오류 action=%s error=%s request_id=%s",
                RECORD_SESSION_TURN_ACTION,
                type(error).__name__,
                turn.request_id,
            )
