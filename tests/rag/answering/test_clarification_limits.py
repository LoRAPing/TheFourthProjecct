import asyncio
import time

from kant4.model_client.transports import DecisionReply, DecisionRequest
from kant4.rag.answering import SessionRecordingAnswerService
from kant4.rag.answering.clarification import read_pending_question
from kant4.rag.prompting.instructions import (
    COMPANY_NAME_CLARIFICATION_MESSAGE,
    COMPANY_NAME_CLARIFICATION_STATELESS_MESSAGE,
)
from kant4.rag.session import SESSION_CACHE_TURN_LIMIT
from kant4.shared_model.types import AnswerStatus, QAResult, QueryRequest
from tests.rag.answering.clarification_support import (
    COMPANY_PROBABILITY,
    COMPANY_REPLY,
    FIRST_QUESTION,
    NO_COMPANY_PROBABILITY,
    SESSION_ID,
    InMemorySessionStore,
    ScriptedDecisionTransport,
    StubSessionReader,
    build_answered_turn,
    build_clarification_turn,
    build_clarifying_service,
)
from tests.rag.answering.test_caching import build_caching_service
from tests.rag.builders import (
    SAMPLE_QUESTION,
    build_request_context,
    build_service_harness,
)

JEV_DELAY_SECONDS = 0.05
LONG_RUN_TURN_COUNT = SESSION_CACHE_TURN_LIMIT + 50


class SlowDecisionTransport(ScriptedDecisionTransport):
    def __init__(self, probabilities: list[float]) -> None:
        super().__init__(probabilities)
        self.waited_milliseconds: list[float] = []

    async def send_decision_request(self, request: DecisionRequest) -> DecisionReply:
        started_at = time.perf_counter()
        await asyncio.sleep(JEV_DELAY_SECONDS)
        reply = await super().send_decision_request(request)
        self.waited_milliseconds.append((time.perf_counter() - started_at) * 1000)
        return reply


class StoringAnswerCache:
    def __init__(self) -> None:
        self._results: dict[str, QAResult] = {}

    def find_answer(self, key: str) -> QAResult | None:
        return self._results.get(key)

    def store_answer(self, key: str, result: QAResult) -> bool:
        self._results[key] = result
        return True


def build_request(
    question: str = SAMPLE_QUESTION, session_id: str | None = None
) -> QueryRequest:
    return QueryRequest(question=question, session_id=session_id)


async def test_clarification_without_session_id_asks_for_company_and_question() -> None:
    inner = build_service_harness()
    service = build_clarifying_service(
        inner.service,
        ScriptedDecisionTransport([NO_COMPANY_PROBABILITY]),
        StubSessionReader(),
        inner.recorder,
    )
    result = await service.answer_question(
        build_request(FIRST_QUESTION), build_request_context()
    )
    assert result.response.status is AnswerStatus.NEEDS_CLARIFICATION
    assert result.response.answer == COMPANY_NAME_CLARIFICATION_STATELESS_MESSAGE


async def test_clarification_without_session_store_asks_for_company_and_question() -> (
    None
):
    inner = build_service_harness()
    service = build_clarifying_service(
        inner.service,
        ScriptedDecisionTransport([NO_COMPANY_PROBABILITY]),
        StubSessionReader(),
        inner.recorder,
        session_enabled=False,
    )
    result = await service.answer_question(
        build_request(FIRST_QUESTION, SESSION_ID), build_request_context()
    )
    assert result.response.answer == COMPANY_NAME_CLARIFICATION_STATELESS_MESSAGE


async def test_clarification_with_session_store_keeps_the_fixed_message() -> None:
    inner = build_service_harness()
    service = build_clarifying_service(
        inner.service,
        ScriptedDecisionTransport([NO_COMPANY_PROBABILITY]),
        StubSessionReader(),
        inner.recorder,
    )
    result = await service.answer_question(
        build_request(FIRST_QUESTION, SESSION_ID), build_request_context()
    )
    assert result.response.answer == COMPANY_NAME_CLARIFICATION_MESSAGE


def test_stateless_message_turn_is_not_a_pending_clarification() -> None:
    stateless_turn = build_clarification_turn(FIRST_QUESTION).model_copy(
        update={"answer": COMPANY_NAME_CLARIFICATION_STATELESS_MESSAGE}
    )
    assert read_pending_question([stateless_turn]) is None


async def test_latency_of_an_answer_includes_the_company_decision_wait() -> None:
    inner = build_service_harness()
    transport = SlowDecisionTransport([COMPANY_PROBABILITY])
    service = build_clarifying_service(
        inner.service,
        transport,
        StubSessionReader(),
        inner.recorder,
    )
    result = await service.answer_question(build_request(), build_request_context())
    assert result.response.status is AnswerStatus.ANSWERED
    assert result.response.meta.latency_ms is not None
    assert result.response.meta.latency_ms >= transport.waited_milliseconds[-1]


async def test_latency_of_a_cache_hit_includes_the_company_decision_wait() -> None:
    inner = build_service_harness()
    answer_cache = StoringAnswerCache()
    transport = SlowDecisionTransport([COMPANY_PROBABILITY, COMPANY_PROBABILITY])
    service = build_clarifying_service(
        build_caching_service(inner, answer_cache),
        transport,
        StubSessionReader(),
        inner.recorder,
    )
    await service.answer_question(build_request(), build_request_context())
    result = await service.answer_question(build_request(), build_request_context())
    assert result.response.meta.cache_hit is True
    assert result.response.meta.latency_ms is not None
    assert result.response.meta.latency_ms >= transport.waited_milliseconds[-1]


async def test_latency_of_a_clarification_includes_the_company_decision_wait() -> None:
    inner = build_service_harness()
    transport = SlowDecisionTransport([NO_COMPANY_PROBABILITY])
    service = build_clarifying_service(
        inner.service,
        transport,
        StubSessionReader(),
        inner.recorder,
    )
    result = await service.answer_question(
        build_request(FIRST_QUESTION, SESSION_ID), build_request_context()
    )
    assert result.response.meta.latency_ms is not None
    assert result.response.meta.latency_ms >= transport.waited_milliseconds[-1]


async def test_first_question_survives_a_clarification_run_beyond_the_read_limit() -> (
    None
):
    store = InMemorySessionStore()
    store.turns.append(build_answered_turn("이전 질문"))
    store.turns.append(build_clarification_turn(FIRST_QUESTION))
    for index in range(LONG_RUN_TURN_COUNT):
        store.turns.append(build_clarification_turn(f"계속 되묻기 {index}"))
    inner = build_service_harness()
    service = SessionRecordingAnswerService(
        build_clarifying_service(
            inner.service,
            ScriptedDecisionTransport([COMPANY_PROBABILITY]),
            store,
            inner.recorder,
        ),
        store,
    )
    await service.answer_question(
        build_request(COMPANY_REPLY, SESSION_ID), build_request_context()
    )
    assert (
        inner.retriever.received_requests[0].query
        == f"{FIRST_QUESTION} {COMPANY_REPLY}"
    )
