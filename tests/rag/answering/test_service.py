import logging
from dataclasses import replace

import pytest

from kant4.model_client.generation import TransportBackedGenerator
from kant4.model_client.transports import (
    ChatReply,
    FakeChatTransport,
    count_whitespace_tokens,
)
from kant4.rag.answering import AnswerDefaults, RagAnswerService
from kant4.rag.answering.follow_up import FollowUpQueryRequest
from kant4.rag.answering.messages import (
    NO_EVIDENCE_ANSWER,
)
from kant4.rag.answering.service import select_answer_messages_builder
from kant4.rag.context import ContextAssembler, PromptTokenCounter, TokenBudget
from kant4.rag.prompting import (
    PROMPT_VERSION,
    build_answer_messages,
    build_rendered_prompt_token_counter,
    extract_source_ids,
)
from kant4.shared_model.errors import (
    IndexNotReadyError,
    InvalidInputError,
    RetrievalError,
)
from kant4.shared_model.interfaces import AnswerService
from kant4.shared_model.types import (
    AnswerStatus,
    Citation,
    ErrorCode,
    GenConfig,
    ModelRef,
    ModelRole,
    RetrievalMode,
)
from tests.model_client.builders import TEST_TIMEOUT_SECONDS, build_chat_model_ref
from tests.model_client.failing_transports import (
    ConnectionFailureChatTransport,
    TimeoutChatTransport,
)
from tests.rag.builders import (
    DEFAULT_TEST_MODE,
    DEFAULT_TEST_RETRIEVAL_COUNT,
    GEN_MAX_NEW_TOKENS,
    SAMPLE_QUESTION,
    ServiceHarness,
    build_answer_chunks,
    build_json_reply,
    build_query_request,
    build_request_context,
    build_service_harness,
)
from tests.rag.conformance import (
    assert_answer_service_abstains_on_empty_context,
    assert_answer_service_conforms,
    assert_answer_service_reports_error,
)

TRACE_ID = "trace-9"
INTERNAL_DETAIL = "internal-detail-4321"
CLARIFICATION_REPLY = "가나전자요"
CLARIFIED_MESSAGE_COUNT = 4
FULL_PROMPT_TOKEN_LIMIT = 4000


def build_transport(*replies: ChatReply) -> FakeChatTransport:
    return FakeChatTransport(replies=list(replies))


def read_sent_user_text(harness: ServiceHarness) -> str:
    assert isinstance(harness.transport, FakeChatTransport)
    return harness.transport.received_requests[0].messages[-1].content


def count_model_requests(harness: ServiceHarness) -> int:
    assert isinstance(harness.transport, FakeChatTransport)
    return len(harness.transport.received_requests)


async def test_service_conforms_to_answer_service_contract() -> None:
    harness = build_service_harness()
    assert isinstance(harness.service, AnswerService)
    result = await assert_answer_service_conforms(harness.service, SAMPLE_QUESTION)
    assert result.response.status is AnswerStatus.ANSWERED


async def test_answer_question_returns_answer_with_citation_for_cited_source() -> None:
    harness = build_service_harness(
        transport=build_transport(build_json_reply(source_ids=("S2",)))
    )
    result = await harness.service.answer_question(
        build_query_request(), build_request_context()
    )
    response = result.response
    assert response.status is AnswerStatus.ANSWERED
    assert response.answer == "소각 예정일은 2025-07-31 입니다."
    assert response.error_code is None
    assert response.citations == [
        Citation(source_id="S2", book_id="doc-2", file_name="doc-2.md", page=2)
    ]


async def test_final_context_equals_the_context_sent_to_the_model() -> None:
    harness = build_service_harness()
    result = await harness.service.answer_question(
        build_query_request(), build_request_context()
    )
    sent_user_text = read_sent_user_text(harness)
    assert [item.chunk for item in result.final_context] == build_answer_chunks()
    assert extract_source_ids(sent_user_text) == [
        item.source_id for item in result.final_context
    ]
    for item in result.final_context:
        assert item.chunk.text in sent_user_text


async def test_final_context_holds_only_chunks_that_fit_the_budget() -> None:
    harness = build_service_harness(context_token_limit=8)
    result = await harness.service.answer_question(
        build_query_request(), build_request_context()
    )
    assert [item.chunk.chunk_id for item in result.final_context] == [
        "doc-1#0",
        "doc-2#0",
    ]
    sent_user_text = read_sent_user_text(harness)
    assert "doc-3#0" not in sent_user_text
    assert extract_source_ids(sent_user_text) == ["S1", "S2"]


async def test_model_input_token_count_holds_the_assembled_token_count() -> None:
    harness = build_service_harness(context_token_limit=8)
    result = await harness.service.answer_question(
        build_query_request(), build_request_context()
    )
    token_counts = [
        model_input.token_count for model_input in harness.recorder.model_inputs
    ]
    assert token_counts == [
        sum(count_whitespace_tokens(item.chunk.text) for item in result.final_context)
    ]


def test_select_answer_messages_builder_builds_messages_for_each_request_kind() -> None:
    plain_builder = select_answer_messages_builder(build_query_request())
    follow_up_builder = select_answer_messages_builder(
        FollowUpQueryRequest(
            question=CLARIFICATION_REPLY, pending_question=SAMPLE_QUESTION
        )
    )
    assert plain_builder([]) == build_answer_messages(SAMPLE_QUESTION, [])
    assert follow_up_builder([]) == build_answer_messages(
        SAMPLE_QUESTION, [], CLARIFICATION_REPLY
    )


def build_full_prompt_harness(
    count_prompt_tokens: PromptTokenCounter,
    max_input_tokens: int = FULL_PROMPT_TOKEN_LIMIT,
) -> ServiceHarness:
    base_harness = build_service_harness()
    service = RagAnswerService(
        base_harness.retriever,
        TransportBackedGenerator(
            base_harness.transport, build_chat_model_ref(), TEST_TIMEOUT_SECONDS
        ),
        ContextAssembler(
            TokenBudget(max_input_tokens, reserved_output_tokens=1),
            count_prompt_tokens,
        ),
        base_harness.recorder,
        AnswerDefaults(
            retrieval_mode=DEFAULT_TEST_MODE,
            retrieval_count=DEFAULT_TEST_RETRIEVAL_COUNT,
            gen_config=GenConfig(do_sample=False, max_new_tokens=GEN_MAX_NEW_TOKENS),
        ),
    )
    return replace(base_harness, service=service)


async def test_follow_up_model_input_counts_every_turn_it_sends() -> None:
    count_prompt_tokens = build_rendered_prompt_token_counter(count_whitespace_tokens)
    harness = build_full_prompt_harness(count_prompt_tokens)
    await harness.service.answer_question(
        FollowUpQueryRequest(
            question=CLARIFICATION_REPLY, pending_question=SAMPLE_QUESTION
        ),
        build_request_context(),
    )
    model_input = harness.recorder.model_inputs[0]
    assert isinstance(harness.transport, FakeChatTransport)
    sent_messages = harness.transport.received_requests[0].messages
    assert [(message.role, message.content) for message in sent_messages] == [
        (message.role, message.content) for message in model_input.messages
    ]
    assert len(model_input.messages) == CLARIFIED_MESSAGE_COUNT
    assert model_input.token_count == count_prompt_tokens(model_input.messages)


async def test_answer_question_reports_invalid_input_when_prompt_alone_is_over() -> (
    None
):
    count_prompt_tokens = build_rendered_prompt_token_counter(count_whitespace_tokens)
    question_only_tokens = count_prompt_tokens(
        build_answer_messages(SAMPLE_QUESTION, [])
    )
    harness = build_full_prompt_harness(count_prompt_tokens, question_only_tokens)
    result = await harness.service.answer_question(
        build_query_request(), build_request_context()
    )
    assert result.response.status is AnswerStatus.ERROR
    assert result.response.error_code is ErrorCode.INVALID_INPUT
    assert isinstance(harness.transport, FakeChatTransport)
    assert harness.transport.received_requests == []


async def test_answer_question_sends_generation_settings_to_the_model() -> None:
    harness = build_service_harness()
    await harness.service.answer_question(
        build_query_request(), build_request_context()
    )
    assert isinstance(harness.transport, FakeChatTransport)
    sent_request = harness.transport.received_requests[0]
    assert sent_request.do_sample is False
    assert sent_request.max_new_tokens == GEN_MAX_NEW_TOKENS
    assert sent_request.messages[0].role == "system"


async def test_answer_question_fills_query_meta() -> None:
    harness = build_service_harness(
        transport=build_transport(build_json_reply(input_tokens=120, output_tokens=30))
    )
    result = await harness.service.answer_question(
        build_query_request(), build_request_context(TRACE_ID)
    )
    meta = result.response.meta
    assert meta.retrieval_mode is RetrievalMode.HYBRID
    assert meta.latency_ms is not None
    assert meta.latency_ms >= 0
    assert (meta.input_tokens, meta.output_tokens) == (120, 30)
    assert meta.cache_hit is False
    assert meta.trace_id == TRACE_ID
    assert meta.model_name == "test-chat"
    assert meta.model_role is ModelRole.BASE
    assert meta.adapter_commit_sha is None
    assert meta.prompt_version == PROMPT_VERSION


async def test_answer_question_reports_model_identity_of_tuned_model() -> None:
    tuned_ref = ModelRef(
        role=ModelRole.TUNED,
        model_name="tuned-model",
        base_model_id="Qwen/Qwen3-14B",
        adapter_commit_sha="abc1234",
    )
    harness = build_service_harness(model_ref=tuned_ref)
    result = await harness.service.answer_question(
        build_query_request(), build_request_context()
    )
    meta = result.response.meta
    assert meta.model_name == "tuned-model"
    assert meta.model_role is ModelRole.TUNED
    assert meta.adapter_commit_sha == "abc1234"


async def test_answer_question_leaves_token_counts_empty_when_unknown() -> None:
    harness = build_service_harness(
        transport=build_transport(
            build_json_reply(input_tokens=None, output_tokens=None)
        )
    )
    result = await harness.service.answer_question(
        build_query_request(), build_request_context()
    )
    assert result.response.meta.input_tokens is None
    assert result.response.meta.output_tokens is None


async def test_answer_question_uses_default_mode_and_count_without_request_mode() -> (
    None
):
    harness = build_service_harness()
    await harness.service.answer_question(
        build_query_request(), build_request_context()
    )
    sent_request = harness.retriever.received_requests[0]
    assert sent_request.mode is RetrievalMode.HYBRID
    assert sent_request.k == DEFAULT_TEST_RETRIEVAL_COUNT
    assert sent_request.query == SAMPLE_QUESTION


async def test_answer_question_uses_mode_given_in_request() -> None:
    harness = build_service_harness()
    result = await harness.service.answer_question(
        build_query_request(mode=RetrievalMode.HYBRID_RERANK), build_request_context()
    )
    assert harness.retriever.received_requests[0].mode is RetrievalMode.HYBRID_RERANK
    assert result.response.meta.retrieval_mode is RetrievalMode.HYBRID_RERANK


async def test_answer_question_rejects_model_status_needs_clarification() -> None:
    reply = build_json_reply(status="needs_clarification", source_ids=())
    harness = build_service_harness(transport=build_transport(reply))
    result = await harness.service.answer_question(
        build_query_request(), build_request_context()
    )
    assert result.response.status is AnswerStatus.ERROR
    assert result.response.error_code is ErrorCode.OUTPUT_INVALID
    assert result.response.citations == []


async def test_answer_question_abstains_without_model_call_for_empty_retrieval() -> (
    None
):
    harness = build_service_harness(chunks=[])
    result = await harness.service.answer_question(
        build_query_request(), build_request_context()
    )
    assert result.response.status is AnswerStatus.ABSTAINED
    assert result.response.answer == NO_EVIDENCE_ANSWER
    assert result.response.citations == []
    assert result.final_context == []
    assert count_model_requests(harness) == 0


async def test_answer_question_abstains_without_model_call_for_tiny_budget() -> None:
    harness = build_service_harness(context_token_limit=2)
    result = await harness.service.answer_question(
        build_query_request(), build_request_context()
    )
    assert result.response.status is AnswerStatus.ABSTAINED
    assert result.response.answer == NO_EVIDENCE_ANSWER
    assert result.final_context == []
    assert count_model_requests(harness) == 0


async def test_abstained_result_without_model_call_follows_contract() -> None:
    harness = build_service_harness(chunks=[])
    result = await assert_answer_service_abstains_on_empty_context(
        harness.service, SAMPLE_QUESTION
    )
    assert result.response.meta.input_tokens is None


@pytest.mark.parametrize(
    "bad_reply",
    [
        build_json_reply(source_ids=("S9",)),
        build_json_reply(status="answered", source_ids=()),
        build_json_reply(status="error"),
        ChatReply(text="JSON 이 아닌 문장"),
        ChatReply(text='{"status": "answered", "answ', finish_reason="length"),
    ],
)
async def test_answer_question_reports_output_invalid_for_bad_model_output(
    bad_reply: ChatReply,
) -> None:
    harness = build_service_harness(transport=build_transport(bad_reply))
    result = await assert_answer_service_reports_error(
        harness.service, SAMPLE_QUESTION, ErrorCode.OUTPUT_INVALID
    )
    assert [item.source_id for item in result.final_context] == ["S1", "S2", "S3"]


async def test_output_invalid_error_keeps_token_counts_of_the_model_call() -> None:
    harness = build_service_harness(
        transport=build_transport(
            ChatReply(text="깨진 출력", input_tokens=50, output_tokens=7)
        )
    )
    result = await harness.service.answer_question(
        build_query_request(), build_request_context()
    )
    assert (result.response.meta.input_tokens, result.response.meta.output_tokens) == (
        50,
        7,
    )


async def test_answer_question_reports_model_timeout() -> None:
    harness = build_service_harness(transport=TimeoutChatTransport())
    result = await assert_answer_service_reports_error(
        harness.service, SAMPLE_QUESTION, ErrorCode.MODEL_TIMEOUT
    )
    assert len(result.final_context) == len(build_answer_chunks())


async def test_answer_question_reports_model_failure() -> None:
    harness = build_service_harness(transport=ConnectionFailureChatTransport())
    await assert_answer_service_reports_error(
        harness.service, SAMPLE_QUESTION, ErrorCode.MODEL_FAILED
    )


@pytest.mark.parametrize(
    ("failure", "expected_code"),
    [
        (IndexNotReadyError("색인 없음"), ErrorCode.INDEX_NOT_READY),
        (RetrievalError("검색 실패"), ErrorCode.RETRIEVAL_FAILED),
        (InvalidInputError("질문이 너무 길다"), ErrorCode.INVALID_INPUT),
    ],
)
async def test_answer_question_maps_retrieval_contract_errors_to_error_codes(
    failure: Exception, expected_code: ErrorCode
) -> None:
    harness = build_service_harness(retriever_failure=failure)
    result = await assert_answer_service_reports_error(
        harness.service, SAMPLE_QUESTION, expected_code
    )
    assert result.final_context == []
    assert count_model_requests(harness) == 0


async def test_answer_question_reports_internal_error_without_raising() -> None:
    harness = build_service_harness(retriever_failure=RuntimeError(INTERNAL_DETAIL))
    result = await assert_answer_service_reports_error(
        harness.service, SAMPLE_QUESTION, ErrorCode.INTERNAL
    )
    assert INTERNAL_DETAIL not in result.response.answer


async def test_error_response_hides_exception_message_from_user() -> None:
    harness = build_service_harness(retriever_failure=RetrievalError(INTERNAL_DETAIL))
    result = await harness.service.answer_question(
        build_query_request(), build_request_context()
    )
    assert INTERNAL_DETAIL not in result.response.answer


async def test_error_is_logged_without_exception_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    harness = build_service_harness(retriever_failure=RetrievalError(INTERNAL_DETAIL))
    with caplog.at_level(logging.WARNING):
        await harness.service.answer_question(
            build_query_request(), build_request_context()
        )
    assert "request-1" in caplog.text
    assert ErrorCode.RETRIEVAL_FAILED.value in caplog.text
    assert INTERNAL_DETAIL not in caplog.text


async def test_unexpected_error_is_logged_with_request_id_and_traceback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    harness = build_service_harness(retriever_failure=RuntimeError(INTERNAL_DETAIL))
    with caplog.at_level(logging.ERROR):
        await harness.service.answer_question(
            build_query_request(), build_request_context()
        )
    assert len(caplog.records) == 1
    assert "request-1" in caplog.records[0].getMessage()
    assert caplog.records[0].exc_info is not None


async def test_unexpected_error_is_recorded_in_trace_as_internal_failure() -> None:
    harness = build_service_harness(retriever_failure=RuntimeError(INTERNAL_DETAIL))
    await harness.service.answer_question(
        build_query_request(), build_request_context(TRACE_ID)
    )
    assert harness.recorder.failures == [ErrorCode.INTERNAL]


async def test_trace_recorder_receives_every_step_with_context_trace_id() -> None:
    harness = build_service_harness()
    await harness.service.answer_question(
        build_query_request(), build_request_context(TRACE_ID)
    )
    assert harness.recorder.calls == [
        ("retrieval", TRACE_ID),
        ("model_input", TRACE_ID),
        ("model_response", TRACE_ID),
        ("close", TRACE_ID),
    ]
    assert harness.recorder.closed_metas[0].trace_id == TRACE_ID


async def test_trace_recorder_records_failure_before_closing_trace() -> None:
    harness = build_service_harness(transport=TimeoutChatTransport())
    await harness.service.answer_question(
        build_query_request(), build_request_context(TRACE_ID)
    )
    assert [name for name, _ in harness.recorder.calls] == [
        "retrieval",
        "model_input",
        "failure",
        "close",
    ]
    assert harness.recorder.failures == [ErrorCode.MODEL_TIMEOUT]


async def test_trace_recorder_skips_model_steps_for_abstained_answer() -> None:
    harness = build_service_harness(chunks=[])
    await harness.service.answer_question(
        build_query_request(), build_request_context(TRACE_ID)
    )
    assert harness.recorder.calls == [("retrieval", TRACE_ID), ("close", TRACE_ID)]


async def test_trace_recorder_gets_none_trace_id_when_context_has_none() -> None:
    harness = build_service_harness()
    await harness.service.answer_question(
        build_query_request(), build_request_context()
    )
    assert {trace_id for _, trace_id in harness.recorder.calls} == {None}
