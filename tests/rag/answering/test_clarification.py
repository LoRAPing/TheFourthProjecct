import logging

import pytest

from kant4.model_client.transports import (
    DecisionConnectionError,
    DecisionRequestTimeoutError,
    DecisionResponseFormatError,
    FakeChatTransport,
    FakeDecisionTransport,
)
from kant4.rag.answering import SessionRecordingAnswerService
from kant4.rag.answering.clarification import read_pending_question
from kant4.rag.answering.messages import find_error_answer
from kant4.rag.prompting import PROMPT_VERSION, build_answer_messages
from kant4.rag.prompting.instructions import COMPANY_NAME_CLARIFICATION_MESSAGE
from kant4.shared_model.errors import ModelCallError
from kant4.shared_model.interfaces import AnswerService
from kant4.shared_model.types import (
    AnswerStatus,
    ErrorCode,
    QueryRequest,
    RetrievalMode,
    SessionTurn,
)
from tests.model_client.builders import build_chat_model_ref
from tests.rag.answering.clarification_support import (
    COMPANY_PROBABILITY,
    COMPANY_REPLY,
    FIRST_QUESTION,
    NO_COMPANY_PROBABILITY,
    SESSION_ID,
    ClarifyingHarness,
    FailingDecisionTransport,
    InMemorySessionStore,
    ScriptedDecisionTransport,
    StubSessionReader,
    build_answered_turn,
    build_clarification_turn,
    build_clarifying_harness,
    build_clarifying_service,
    build_session_turn,
)
from tests.rag.answering.test_caching import (
    ScriptedAnswerCache,
    build_caching_service,
)
from tests.rag.answering.test_session_recording import (
    RecordingSessionRecorder,
    SteppingClock,
)
from tests.rag.builders import (
    SAMPLE_QUESTION,
    build_answer_chunks,
    build_json_reply,
    build_request_context,
    build_service_harness,
)
from tests.rag.conformance import assert_answer_service_conforms

TRACE_ID = "trace-11"
INTERNAL_DETAIL = "internal-detail-7788"
FOLLOW_UP_MODEL_MESSAGE_COUNT = 4
SINGLE_MODEL_MESSAGE_COUNT = 2
TWO_CACHE_KEYS = 2


def build_request(
    question: str = SAMPLE_QUESTION, session_id: str | None = None
) -> QueryRequest:
    return QueryRequest(question=question, session_id=session_id)


def count_model_requests(harness: ClarifyingHarness) -> int:
    assert isinstance(harness.inner.transport, FakeChatTransport)
    return len(harness.inner.transport.received_requests)


def read_sent_messages(harness: ClarifyingHarness) -> list[tuple[str, str]]:
    assert isinstance(harness.inner.transport, FakeChatTransport)
    sent_request = harness.inner.transport.received_requests[0]
    return [(message.role, message.content) for message in sent_request.messages]


async def test_clarifying_service_conforms_to_answer_service_contract() -> None:
    harness = build_clarifying_harness(build_service_harness(), [COMPANY_PROBABILITY])
    assert isinstance(harness.service, AnswerService)
    result = await assert_answer_service_conforms(harness.service, SAMPLE_QUESTION)
    assert result.response.status is AnswerStatus.ANSWERED


async def test_question_with_company_follows_the_existing_single_question_path() -> (
    None
):
    harness = build_clarifying_harness(build_service_harness(), [COMPANY_PROBABILITY])
    result = await harness.service.answer_question(
        build_request(), build_request_context()
    )
    assert result.response.status is AnswerStatus.ANSWERED
    assert len(read_sent_messages(harness)) == SINGLE_MODEL_MESSAGE_COUNT
    assert harness.inner.retriever.received_requests[0].query == SAMPLE_QUESTION
    assert harness.decisions.received_requests[0].state_text == SAMPLE_QUESTION


async def test_question_without_company_gets_fixed_message_without_calls() -> None:
    harness = build_clarifying_harness(
        build_service_harness(), [NO_COMPANY_PROBABILITY]
    )
    result = await harness.service.answer_question(
        build_request(FIRST_QUESTION, SESSION_ID), build_request_context(TRACE_ID)
    )
    response = result.response
    assert response.status is AnswerStatus.NEEDS_CLARIFICATION
    assert response.answer == COMPANY_NAME_CLARIFICATION_MESSAGE
    assert response.citations == []
    assert response.error_code is None
    assert result.final_context == []
    assert count_model_requests(harness) == 0
    assert harness.inner.retriever.received_requests == []


async def test_clarification_response_closes_the_trace_normally() -> None:
    harness = build_clarifying_harness(
        build_service_harness(), [NO_COMPANY_PROBABILITY]
    )
    result = await harness.service.answer_question(
        build_request(FIRST_QUESTION), build_request_context(TRACE_ID)
    )
    recorder = harness.inner.recorder
    assert recorder.calls == [("close", TRACE_ID)]
    assert recorder.failures == []
    meta = recorder.closed_metas[0]
    assert meta == result.response.meta
    assert meta.trace_id == TRACE_ID
    assert meta.retrieval_mode is RetrievalMode.HYBRID
    assert meta.latency_ms is not None
    assert meta.input_tokens is None
    assert meta.cache_hit is False
    assert meta.model_name == build_chat_model_ref().model_name
    assert meta.prompt_version == PROMPT_VERSION


async def test_reply_with_company_after_pending_sends_four_message_input() -> None:
    session_reader = StubSessionReader([build_clarification_turn(FIRST_QUESTION)])
    harness = build_clarifying_harness(
        build_service_harness(), [COMPANY_PROBABILITY], session_reader
    )
    result = await harness.service.answer_question(
        build_request(COMPANY_REPLY, SESSION_ID), build_request_context()
    )
    expected_items = result.final_context
    assert [item.chunk for item in expected_items] == build_answer_chunks()
    expected_messages = build_answer_messages(
        FIRST_QUESTION, expected_items, COMPANY_REPLY
    )
    assert read_sent_messages(harness) == [
        (message.role, message.content) for message in expected_messages
    ]
    assert len(expected_messages) == FOLLOW_UP_MODEL_MESSAGE_COUNT
    assert expected_messages[2].content == COMPANY_NAME_CLARIFICATION_MESSAGE
    assert result.response.status is AnswerStatus.ANSWERED
    assert result.response.citations[0].source_id == "S1"


async def test_follow_up_searches_with_the_pending_question_and_the_reply() -> None:
    session_reader = StubSessionReader([build_clarification_turn(FIRST_QUESTION)])
    harness = build_clarifying_harness(
        build_service_harness(), [COMPANY_PROBABILITY], session_reader
    )
    await harness.service.answer_question(
        build_request(COMPANY_REPLY, SESSION_ID), build_request_context()
    )
    assert (
        harness.inner.retriever.received_requests[0].query
        == f"{FIRST_QUESTION} {COMPANY_REPLY}"
    )
    assert harness.decisions.received_requests[0].state_text == COMPANY_REPLY


async def test_follow_up_answer_is_checked_by_the_existing_validator() -> None:
    session_reader = StubSessionReader([build_clarification_turn(FIRST_QUESTION)])
    transport = FakeChatTransport(replies=[build_json_reply(source_ids=("S9",))])
    harness = build_clarifying_harness(
        build_service_harness(transport=transport),
        [COMPANY_PROBABILITY],
        session_reader,
    )
    result = await harness.service.answer_question(
        build_request(COMPANY_REPLY, SESSION_ID), build_request_context()
    )
    assert result.response.status is AnswerStatus.ERROR
    assert result.response.error_code is ErrorCode.OUTPUT_INVALID


async def test_reply_without_company_asks_again_and_keeps_pending_question() -> None:
    store = InMemorySessionStore()
    harness = build_clarifying_harness(
        build_service_harness(),
        [NO_COMPANY_PROBABILITY, NO_COMPANY_PROBABILITY, COMPANY_PROBABILITY],
        store,
    )
    service = SessionRecordingAnswerService(
        harness.service, store, SteppingClock().read_time
    )
    first = await service.answer_question(
        build_request(FIRST_QUESTION, SESSION_ID), build_request_context()
    )
    second = await service.answer_question(
        build_request("그냥 알려 주세요", SESSION_ID), build_request_context()
    )
    third = await service.answer_question(
        build_request(COMPANY_REPLY, SESSION_ID), build_request_context()
    )
    assert first.response.status is AnswerStatus.NEEDS_CLARIFICATION
    assert second.response.status is AnswerStatus.NEEDS_CLARIFICATION
    assert [turn.status for turn in store.turns[:2]] == [
        AnswerStatus.NEEDS_CLARIFICATION
    ] * 2
    assert third.response.status is AnswerStatus.ANSWERED
    assert (
        harness.inner.retriever.received_requests[0].query
        == f"{FIRST_QUESTION} {COMPANY_REPLY}"
    )
    assert len(read_sent_messages(harness)) == FOLLOW_UP_MODEL_MESSAGE_COUNT
    assert FIRST_QUESTION in read_sent_messages(harness)[1][1]


def test_pending_question_is_the_first_question_of_the_trailing_clarification_run() -> (
    None
):
    turns = [
        build_clarification_turn("오래된 질문"),
        build_answered_turn("삼성전자 매출은?"),
        build_clarification_turn(FIRST_QUESTION),
        build_clarification_turn("그냥 알려 주세요"),
    ]
    assert read_pending_question(turns) == FIRST_QUESTION


@pytest.mark.parametrize(
    "turns",
    [
        [],
        [build_answered_turn("삼성전자 매출은?")],
        [build_clarification_turn("질문"), build_answered_turn("답한 질문")],
        [
            build_session_turn(
                "질문", AnswerStatus.NEEDS_CLARIFICATION, "모델이 만든 되묻기"
            )
        ],
        [build_session_turn("질문", AnswerStatus.ABSTAINED)],
    ],
)
def test_no_pending_question_unless_the_last_turn_is_the_fixed_clarification(
    turns: list[SessionTurn],
) -> None:
    assert read_pending_question(turns) is None


async def test_question_with_company_but_no_pending_question_stays_single() -> None:
    session_reader = StubSessionReader([build_answered_turn("이전 질문")])
    harness = build_clarifying_harness(
        build_service_harness(), [COMPANY_PROBABILITY], session_reader
    )
    await harness.service.answer_question(
        build_request(SAMPLE_QUESTION, SESSION_ID), build_request_context()
    )
    assert session_reader.requested_session_ids == [SESSION_ID]
    assert len(read_sent_messages(harness)) == SINGLE_MODEL_MESSAGE_COUNT


async def test_request_without_session_id_never_reads_the_session() -> None:
    session_reader = StubSessionReader([build_clarification_turn(FIRST_QUESTION)])
    harness = build_clarifying_harness(
        build_service_harness(), [COMPANY_PROBABILITY], session_reader
    )
    await harness.service.answer_question(
        build_request(COMPANY_REPLY), build_request_context()
    )
    assert session_reader.requested_session_ids == []
    assert len(read_sent_messages(harness)) == SINGLE_MODEL_MESSAGE_COUNT


async def test_request_without_session_id_still_receives_the_clarification() -> None:
    session_reader = StubSessionReader()
    harness = build_clarifying_harness(
        build_service_harness(), [NO_COMPANY_PROBABILITY], session_reader
    )
    result = await harness.service.answer_question(
        build_request(FIRST_QUESTION), build_request_context()
    )
    assert result.response.status is AnswerStatus.NEEDS_CLARIFICATION
    assert session_reader.requested_session_ids == []


async def test_missing_session_is_treated_as_no_pending_question() -> None:
    harness = build_clarifying_harness(
        build_service_harness(), [COMPANY_PROBABILITY], StubSessionReader(None)
    )
    result = await harness.service.answer_question(
        build_request(COMPANY_REPLY, SESSION_ID), build_request_context()
    )
    assert result.response.status is AnswerStatus.ANSWERED
    assert len(read_sent_messages(harness)) == SINGLE_MODEL_MESSAGE_COUNT


@pytest.mark.parametrize(
    "failure", [ModelCallError(INTERNAL_DETAIL), RuntimeError(INTERNAL_DETAIL)]
)
async def test_session_read_failure_is_logged_and_treated_as_no_pending_question(
    failure: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    session_reader = StubSessionReader(failure=failure)
    harness = build_clarifying_harness(
        build_service_harness(), [COMPANY_PROBABILITY], session_reader
    )
    with caplog.at_level(logging.WARNING):
        result = await harness.service.answer_question(
            build_request(COMPANY_REPLY, SESSION_ID), build_request_context()
        )
    assert result.response.status is AnswerStatus.ANSWERED
    assert len(read_sent_messages(harness)) == SINGLE_MODEL_MESSAGE_COUNT
    assert "find_pending_clarification" in caplog.text
    assert type(failure).__name__ in caplog.text


@pytest.mark.parametrize(
    ("failure", "expected_code"),
    [
        (DecisionRequestTimeoutError(INTERNAL_DETAIL), ErrorCode.MODEL_TIMEOUT),
        (DecisionConnectionError(INTERNAL_DETAIL), ErrorCode.MODEL_FAILED),
        (DecisionResponseFormatError(INTERNAL_DETAIL), ErrorCode.OUTPUT_INVALID),
    ],
)
async def test_decision_failure_maps_to_the_existing_error_codes(
    failure: Exception, expected_code: ErrorCode
) -> None:
    inner = build_service_harness()
    service = build_clarifying_service(
        inner.service,
        FailingDecisionTransport(failure),
        StubSessionReader(),
        inner.recorder,
    )
    result = await service.answer_question(
        build_request(), build_request_context(TRACE_ID)
    )
    response = result.response
    assert response.status is AnswerStatus.ERROR
    assert response.error_code is expected_code
    assert response.answer == find_error_answer(expected_code)
    assert INTERNAL_DETAIL not in response.model_dump_json()
    assert inner.recorder.failures == [expected_code]
    assert inner.recorder.calls == [("failure", TRACE_ID), ("close", TRACE_ID)]
    assert inner.retriever.received_requests == []


async def test_decision_failure_is_not_recorded_in_the_session() -> None:
    inner = build_service_harness()
    clarifying = build_clarifying_service(
        inner.service,
        FailingDecisionTransport(DecisionConnectionError(INTERNAL_DETAIL)),
        StubSessionReader(),
        inner.recorder,
    )
    recorder = RecordingSessionRecorder()
    service = SessionRecordingAnswerService(clarifying, recorder)
    await service.answer_question(
        build_request(session_id=SESSION_ID), build_request_context()
    )
    assert recorder.recorded == []


async def test_clarification_response_is_recorded_in_the_session() -> None:
    harness = build_clarifying_harness(
        build_service_harness(), [NO_COMPANY_PROBABILITY]
    )
    recorder = RecordingSessionRecorder()
    service = SessionRecordingAnswerService(harness.service, recorder)
    await service.answer_question(
        build_request(FIRST_QUESTION, SESSION_ID), build_request_context()
    )
    [(recorded_session_id, turn)] = recorder.recorded
    assert recorded_session_id == SESSION_ID
    assert turn.question == FIRST_QUESTION
    assert turn.status is AnswerStatus.NEEDS_CLARIFICATION
    assert turn.answer == COMPANY_NAME_CLARIFICATION_MESSAGE


async def test_clarification_response_is_not_stored_in_the_answer_cache() -> None:
    inner = build_service_harness()
    answer_cache = ScriptedAnswerCache()
    service = build_clarifying_service(
        build_caching_service(inner, answer_cache),
        ScriptedDecisionTransport([NO_COMPANY_PROBABILITY]),
        StubSessionReader(),
        inner.recorder,
    )
    await service.answer_question(
        build_request(FIRST_QUESTION), build_request_context()
    )
    assert answer_cache.found_keys == []
    assert answer_cache.stored_keys == []


async def test_follow_up_answer_uses_its_own_cache_key() -> None:
    inner = build_service_harness(
        transport=FakeChatTransport(replies=[build_json_reply(), build_json_reply()])
    )
    answer_cache = ScriptedAnswerCache()
    service = build_clarifying_service(
        build_caching_service(inner, answer_cache),
        ScriptedDecisionTransport([COMPANY_PROBABILITY, COMPANY_PROBABILITY]),
        StubSessionReader([build_clarification_turn(FIRST_QUESTION)]),
        inner.recorder,
    )
    await service.answer_question(
        build_request(COMPANY_REPLY, SESSION_ID), build_request_context()
    )
    await service.answer_question(build_request(COMPANY_REPLY), build_request_context())
    assert len(set(answer_cache.stored_keys)) == TWO_CACHE_KEYS


async def test_default_fake_decision_transport_keeps_the_existing_behavior() -> None:
    inner = build_service_harness()
    service = build_clarifying_service(
        inner.service, FakeDecisionTransport(), StubSessionReader(), inner.recorder
    )
    result = await service.answer_question(build_request(), build_request_context())
    assert result.response.status is AnswerStatus.ANSWERED
