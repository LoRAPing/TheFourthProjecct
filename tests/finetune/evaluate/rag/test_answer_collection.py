from kant4.finetune.evaluate.rag.answer_collection import AnswerCollector
from kant4.observability import NoopTraceRecorder
from kant4.shared_model.types import AnswerStatus, QAResult, QueryRequest
from tests.finetune.evaluate.rag.builders import (
    ANSWER_TEXT,
    CLARIFICATION_REPLY,
    build_context_item,
    build_item,
    build_response,
)
from tests.finetune.evaluate.rag.fakes import (
    NEEDS_CLARIFICATION_ANSWER,
    FakeAnswerService,
    build_clarifying_result,
)

MAX_QUESTION_LENGTH = 500


def build_collector(service: FakeAnswerService) -> AnswerCollector:
    return AnswerCollector(service, NoopTraceRecorder())


def answer_after_clarification(request: QueryRequest) -> QAResult:
    if request.question == CLARIFICATION_REPLY:
        return QAResult(
            response=build_response(answer=ANSWER_TEXT),
            final_context=[build_context_item(7)],
        )
    return build_clarifying_result()


async def test_collect_answer_returns_response_and_final_context() -> None:
    service = FakeAnswerService()

    collected = await build_collector(service).collect_answer_safely(build_item())

    assert collected.response is not None
    assert collected.response.answer == ANSWER_TEXT
    assert [item.source_id for item in collected.final_context] == ["S1"]
    assert collected.clarification_turns == 0
    assert collected.failure_reason is None
    assert service.requests[0].session_id is None


async def test_collect_answer_sends_reply_in_same_session_after_clarification() -> None:
    service = FakeAnswerService(answer_after_clarification)
    item = build_item(clarification_reply=CLARIFICATION_REPLY)

    collected = await build_collector(service).collect_answer_safely(item)

    assert [request.question for request in service.requests] == [
        item.question,
        CLARIFICATION_REPLY,
    ]
    session_ids = {request.session_id for request in service.requests}
    assert len(session_ids) == 1
    session_id = session_ids.pop()
    assert session_id is not None
    assert session_id.startswith("eval-")
    assert collected.clarification_turns == 1
    assert collected.response is not None
    assert collected.response.status is AnswerStatus.ANSWERED
    assert [entry.source_id for entry in collected.final_context] == ["S7"]


async def test_collect_answer_skips_reply_when_service_answers_the_first_question() -> (
    None
):
    service = FakeAnswerService()
    item = build_item(clarification_reply=CLARIFICATION_REPLY)

    collected = await build_collector(service).collect_answer_safely(item)

    assert len(service.requests) == 1
    assert collected.clarification_turns == 0
    assert collected.response is not None
    assert collected.response.status is AnswerStatus.ANSWERED


async def test_collect_answer_keeps_clarification_when_item_has_no_reply() -> None:
    service = FakeAnswerService(lambda request: build_clarifying_result())

    collected = await build_collector(service).collect_answer_safely(build_item())

    assert len(service.requests) == 1
    assert collected.response is not None
    assert collected.response.status is AnswerStatus.NEEDS_CLARIFICATION
    assert collected.response.answer == NEEDS_CLARIFICATION_ANSWER


async def test_collect_answer_keeps_clarification_when_reply_does_not_resolve_it() -> (
    None
):
    service = FakeAnswerService(lambda request: build_clarifying_result())
    item = build_item(clarification_reply=CLARIFICATION_REPLY)

    collected = await build_collector(service).collect_answer_safely(item)

    assert len(service.requests) == 2
    assert collected.clarification_turns == 1
    assert collected.response is not None
    assert collected.response.status is AnswerStatus.NEEDS_CLARIFICATION


async def test_collect_answer_records_failure_when_service_raises() -> None:
    def raise_timeout(request: QueryRequest) -> QAResult:
        raise TimeoutError

    collected = await build_collector(
        FakeAnswerService(raise_timeout)
    ).collect_answer_safely(build_item())

    assert collected.response is None
    assert collected.failure_reason == "답변 수집 실패(TimeoutError)"


async def test_collect_answer_records_failure_when_question_is_too_long() -> None:
    long_item = build_item().model_copy(
        update={"question": "가" * (MAX_QUESTION_LENGTH + 1)}
    )

    collected = await build_collector(FakeAnswerService()).collect_answer_safely(
        long_item
    )

    assert collected.response is None
    assert collected.failure_reason == "답변 수집 실패(ValidationError)"


async def test_collect_answers_keeps_order_and_isolates_failures() -> None:
    def fail_for_second_item(request: QueryRequest) -> QAResult:
        if request.question.endswith("둘째"):
            raise RuntimeError
        return QAResult(response=build_response(), final_context=[])

    items = [
        build_item("1"),
        build_item("2").model_copy(update={"question": "질문 둘째"}),
        build_item("3"),
    ]

    collected = await build_collector(
        FakeAnswerService(fail_for_second_item)
    ).collect_answers(items, limit=2)

    assert [entry.item.item_id for entry in collected] == ["1", "2", "3"]
    assert [entry.failure_reason is None for entry in collected] == [True, False, True]
