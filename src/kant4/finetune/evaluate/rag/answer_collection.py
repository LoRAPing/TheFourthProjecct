import logging
import uuid
from collections.abc import Sequence

from kant4.finetune.evaluate.rag.concurrency import map_with_limit
from kant4.finetune.evaluate.rag.evaluation_types import CollectedAnswer, EvaluationItem
from kant4.shared_model.interfaces import AnswerService, TraceRecorder
from kant4.shared_model.types import (
    AnswerStatus,
    QAResult,
    QueryRequest,
    RequestContext,
)

logger = logging.getLogger(__name__)

SESSION_ID_PREFIX = "eval-"
COLLECT_ANSWER_ACTION = "collect_answer"


def build_evaluation_session_id() -> str:
    return f"{SESSION_ID_PREFIX}{uuid.uuid4().hex}"


class AnswerCollector:
    def __init__(
        self, answer_service: AnswerService, trace_recorder: TraceRecorder
    ) -> None:
        self._answer_service = answer_service
        self._trace_recorder = trace_recorder

    async def collect_answers(
        self, items: Sequence[EvaluationItem], limit: int
    ) -> list[CollectedAnswer]:
        return await map_with_limit(items, limit, self.collect_answer_safely)

    async def collect_answer_safely(self, item: EvaluationItem) -> CollectedAnswer:
        try:
            return await self._collect_conversation(item)
        except Exception as error:
            logger.warning(
                "답변 수집 실패 action=%s item_id=%s error=%s",
                COLLECT_ANSWER_ACTION,
                item.item_id,
                type(error).__name__,
            )
            return CollectedAnswer(
                item=item, failure_reason=f"답변 수집 실패({type(error).__name__})"
            )

    async def _collect_conversation(self, item: EvaluationItem) -> CollectedAnswer:
        session_id = (
            None if item.clarification_reply is None else build_evaluation_session_id()
        )
        result = await self._ask_question(item.question, session_id)
        clarification_turns = 0
        if (
            item.clarification_reply is not None
            and result.response.status is AnswerStatus.NEEDS_CLARIFICATION
        ):
            result = await self._ask_question(item.clarification_reply, session_id)
            clarification_turns = 1
        return CollectedAnswer(
            item=item,
            response=result.response,
            final_context=result.final_context,
            clarification_turns=clarification_turns,
        )

    async def _ask_question(self, question: str, session_id: str | None) -> QAResult:
        request = QueryRequest(question=question, session_id=session_id)
        request_id = uuid.uuid4().hex
        context = RequestContext(
            request_id=request_id,
            trace_id=self._trace_recorder.open_request_trace(request_id, question),
        )
        return await self._answer_service.answer_question(request, context)
