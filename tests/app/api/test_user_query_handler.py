import logging
import re

import pytest

from kant4.app.api.readiness import ServiceReadiness
from kant4.app.api.user_query_handler import (
    UserQueryHandler,
    build_index_not_ready_response,
)
from kant4.app.request_context import RequestContextFactory
from kant4.rag.answering.messages import find_error_answer, find_error_reason
from kant4.shared_model.types import (
    AnswerStatus,
    ErrorCode,
    RetrievalMode,
)
from tests.app.builders import (
    STUB_REQUEST_ID,
    StaticTraceRecorder,
    StubAnswerService,
    build_ready_readiness,
    build_stub_response,
)
from tests.rag.builders import SAMPLE_QUESTION, build_query_request

HEX_REQUEST_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
HANDLER_LOGGER_NAME = "kant4.app.api.user_query_handler"


def build_unready_readiness_for_hybrid() -> ServiceReadiness:
    return ServiceReadiness(
        index_name="missing-index", default_retrieval_mode=RetrievalMode.HYBRID
    )


def test_build_index_not_ready_response_is_an_error_response_without_model_fields() -> (
    None
):
    response = build_index_not_ready_response(
        build_query_request(SAMPLE_QUESTION), build_unready_readiness_for_hybrid()
    )
    assert response.status is AnswerStatus.ERROR
    assert response.error_code is ErrorCode.INDEX_NOT_READY
    assert response.answer == find_error_answer(ErrorCode.INDEX_NOT_READY)
    assert response.reason == find_error_reason(ErrorCode.INDEX_NOT_READY)
    assert response.citations == []
    assert HEX_REQUEST_ID_PATTERN.fullmatch(response.request_id)
    assert response.meta.model_name is None
    assert response.meta.trace_id is None


def test_build_index_not_ready_response_uses_requested_mode_or_the_default() -> None:
    readiness = build_unready_readiness_for_hybrid()
    requested = build_index_not_ready_response(
        build_query_request(SAMPLE_QUESTION, RetrievalMode.NAIVE), readiness
    )
    defaulted = build_index_not_ready_response(
        build_query_request(SAMPLE_QUESTION), readiness
    )
    assert requested.meta.retrieval_mode is RetrievalMode.NAIVE
    assert defaulted.meta.retrieval_mode is RetrievalMode.HYBRID


async def test_answer_user_query_skips_trace_and_service_when_not_ready() -> None:
    recorder = StaticTraceRecorder("trace-1")
    handler = UserQueryHandler(
        build_unready_readiness_for_hybrid(), RequestContextFactory(recorder)
    )
    response = await handler.answer_user_query(build_query_request(SAMPLE_QUESTION))
    assert response.error_code is ErrorCode.INDEX_NOT_READY
    assert recorder.opened == []


async def test_answer_user_query_passes_request_and_opened_context_to_the_service() -> (
    None
):
    service = StubAnswerService(build_stub_response(AnswerStatus.ANSWERED))
    recorder = StaticTraceRecorder("trace-7")
    handler = UserQueryHandler(
        build_ready_readiness(service), RequestContextFactory(recorder)
    )
    request = build_query_request(SAMPLE_QUESTION, RetrievalMode.NAIVE)
    response = await handler.answer_user_query(request)
    assert response.request_id == STUB_REQUEST_ID
    assert service.received_requests == [request]
    context = service.received_contexts[0]
    assert context.trace_id == "trace-7"
    assert recorder.opened == [(context.request_id, SAMPLE_QUESTION)]


async def test_answer_user_query_proceeds_with_no_trace_id() -> None:
    service = StubAnswerService(build_stub_response(AnswerStatus.ABSTAINED))
    handler = UserQueryHandler(
        build_ready_readiness(service), RequestContextFactory(StaticTraceRecorder(None))
    )
    response = await handler.answer_user_query(build_query_request(SAMPLE_QUESTION))
    assert response.status is AnswerStatus.ABSTAINED
    assert service.received_contexts[0].trace_id is None


async def test_answer_user_query_logs_request_id_and_status_but_not_the_question(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    service = StubAnswerService(build_stub_response(AnswerStatus.ANSWERED))
    handler = UserQueryHandler(
        build_ready_readiness(service), RequestContextFactory(StaticTraceRecorder(None))
    )
    await handler.answer_user_query(build_query_request(SAMPLE_QUESTION))
    handler_messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == HANDLER_LOGGER_NAME
    ]
    assert len(handler_messages) == 1
    assert STUB_REQUEST_ID in handler_messages[0]
    assert "answered" in handler_messages[0]
    assert SAMPLE_QUESTION not in caplog.text
