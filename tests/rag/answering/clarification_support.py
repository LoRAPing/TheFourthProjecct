from dataclasses import dataclass
from datetime import UTC, datetime

from kant4.model_client.decision import TransportBackedYesNoDecider
from kant4.model_client.transports import (
    DecisionReply,
    DecisionRequest,
    DecisionTransport,
)
from kant4.rag.answering import (
    ClarificationMetaBasis,
    ClarificationSessionAccess,
    CompanyClarifyingAnswerService,
    CompanyDetector,
)
from kant4.rag.prompting.instructions import COMPANY_NAME_CLARIFICATION_MESSAGE
from kant4.shared_model.interfaces import AnswerService, SessionService, TraceRecorder
from kant4.shared_model.types import (
    AnswerStatus,
    RetrievalMode,
    SessionInfo,
    SessionTurn,
)
from tests.model_client.builders import TEST_TIMEOUT_SECONDS, build_chat_model_ref
from tests.rag.builders import ServiceHarness

DETECTION_THRESHOLD = 0.5
SESSION_ID = "session-0001"
FIRST_QUESTION = "매출액은 얼마인가요?"
COMPANY_REPLY = "삼성전자요"
ASKED_AT = datetime(2026, 12, 1, 9, 30, tzinfo=UTC)
NO_COMPANY_PROBABILITY = 0.04
COMPANY_PROBABILITY = 0.97


class ScriptedDecisionTransport:
    def __init__(self, probabilities: list[float]) -> None:
        self._remaining = list(probabilities)
        self.received_requests: list[DecisionRequest] = []

    async def send_decision_request(self, request: DecisionRequest) -> DecisionReply:
        self.received_requests.append(request)
        return DecisionReply(yes_probability=self._remaining.pop(0))


class FailingDecisionTransport:
    def __init__(self, failure: Exception) -> None:
        self._failure = failure

    async def send_decision_request(self, request: DecisionRequest) -> DecisionReply:
        raise self._failure


class StubSessionReader:
    def __init__(
        self, turns: list[SessionTurn] | None = None, failure: Exception | None = None
    ) -> None:
        self._turns = turns
        self._failure = failure
        self.requested_session_ids: list[str] = []

    async def get_session(self, session_id: str, limit: int) -> SessionInfo | None:
        self.requested_session_ids.append(session_id)
        if self._failure is not None:
            raise self._failure
        if self._turns is None:
            return None
        return SessionInfo(
            session_id=session_id,
            created_at=ASKED_AT,
            last_active_at=ASKED_AT,
            turn_count=len(self._turns),
            turns=self._turns,
        )


class InMemorySessionStore:
    def __init__(self) -> None:
        self.turns: list[SessionTurn] = []

    def append_turn(self, session_id: str, turn: SessionTurn) -> None:
        self.turns.append(turn)

    async def get_session(self, session_id: str, limit: int) -> SessionInfo | None:
        if not self.turns:
            return None
        return SessionInfo(
            session_id=session_id,
            created_at=ASKED_AT,
            last_active_at=ASKED_AT,
            turn_count=len(self.turns),
            turns=self.turns[-limit:],
        )


def build_session_turn(
    question: str,
    status: AnswerStatus,
    answer: str = COMPANY_NAME_CLARIFICATION_MESSAGE,
) -> SessionTurn:
    return SessionTurn(
        request_id=f"request-{question}",
        asked_at=ASKED_AT,
        question=question,
        retrieval_mode=RetrievalMode.HYBRID,
        status=status,
        answer=answer,
    )


def build_clarification_turn(question: str) -> SessionTurn:
    return build_session_turn(question, AnswerStatus.NEEDS_CLARIFICATION)


def build_answered_turn(question: str) -> SessionTurn:
    return build_session_turn(question, AnswerStatus.ANSWERED, "답변입니다.")


def build_detector(transport: DecisionTransport) -> CompanyDetector:
    return CompanyDetector(
        TransportBackedYesNoDecider(transport, "test-decision", TEST_TIMEOUT_SECONDS),
        DETECTION_THRESHOLD,
    )


def build_clarifying_service(
    answer_service: AnswerService,
    transport: DecisionTransport,
    session_reader: SessionService,
    trace_recorder: TraceRecorder,
    session_enabled: bool = True,
) -> CompanyClarifyingAnswerService:
    return CompanyClarifyingAnswerService(
        answer_service,
        build_detector(transport),
        ClarificationSessionAccess(session_reader, session_enabled),
        trace_recorder,
        ClarificationMetaBasis(build_chat_model_ref(), RetrievalMode.HYBRID),
    )


@dataclass(frozen=True)
class ClarifyingHarness:
    service: CompanyClarifyingAnswerService
    inner: ServiceHarness
    decisions: ScriptedDecisionTransport
    session_reader: SessionService


def build_clarifying_harness(
    inner: ServiceHarness,
    probabilities: list[float],
    session_reader: SessionService | None = None,
) -> ClarifyingHarness:
    decisions = ScriptedDecisionTransport(probabilities)
    reader = StubSessionReader() if session_reader is None else session_reader
    service = build_clarifying_service(inner.service, decisions, reader, inner.recorder)
    return ClarifyingHarness(service, inner, decisions, reader)
