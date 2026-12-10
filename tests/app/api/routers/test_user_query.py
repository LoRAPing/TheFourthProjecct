import logging
import re
from http import HTTPStatus

import pytest

from kant4.app.api.error_status import ERROR_HTTP_STATUS, HTTP_INTERNAL_SERVER_ERROR
from kant4.app.api.factory import assemble_api_app, create_api_app
from kant4.app.api.routers.user_query import build_query_json_response
from kant4.app.request_context import RequestContextFactory
from kant4.model_client.transports import ChatTransport, FakeChatTransport
from kant4.observability import NoopTraceRecorder
from kant4.rag.session import NoSessionStore
from kant4.shared_model.types import (
    AnswerStatus,
    ErrorCode,
    ModelRole,
    QueryResponse,
    RetrievalMode,
)
from kant4.util import Settings
from tests.app.api.client import ApiTestClient
from tests.app.builders import (
    NO_CONTEXT_ENVIRONMENT,
    OVER_LIMIT_QUESTION,
    UNIQUE_QUESTION,
    UNIQUE_QUESTION_WORD,
    StubAnswerService,
    build_ready_readiness,
    build_stub_response,
    install_chat_transport,
    prepare_indexed_settings,
)
from tests.model_client.failing_transports import TimeoutChatTransport
from tests.rag.builders import (
    SAMPLE_QUESTION,
    build_json_reply,
    build_service_harness,
)

HEX_REQUEST_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
USER_QUERY_PATH = "/userquery"


def build_stub_client(response: QueryResponse) -> ApiTestClient:
    readiness = build_ready_readiness(StubAnswerService(response))
    return ApiTestClient(
        assemble_api_app(
            readiness, RequestContextFactory(NoopTraceRecorder()), NoSessionStore()
        )
    )


def post_question(client: ApiTestClient, mode: str | None = None) -> QueryResponse:
    request_body = {"question": SAMPLE_QUESTION, "retrieval_mode": mode}
    http_response = client.post(USER_QUERY_PATH, request_body)
    assert http_response.status_code == HTTPStatus.OK
    return QueryResponse.model_validate_json(http_response.text)


def test_build_query_json_response_uses_the_status_of_the_response() -> None:
    ok_response = build_query_json_response(build_stub_response(AnswerStatus.ANSWERED))
    error_response = build_query_json_response(
        build_stub_response(AnswerStatus.ERROR, ErrorCode.MODEL_TIMEOUT)
    )
    assert ok_response.status_code == HTTPStatus.OK
    assert error_response.status_code == HTTPStatus.GATEWAY_TIMEOUT


def test_post_user_query_answers_with_citations_and_model_fields(
    indexed_settings: Settings,
) -> None:
    client = ApiTestClient(create_api_app(indexed_settings))
    http_response = client.post(USER_QUERY_PATH, {"question": SAMPLE_QUESTION})
    assert http_response.status_code == HTTPStatus.OK
    body = QueryResponse.model_validate_json(http_response.text)
    assert body.status is AnswerStatus.ANSWERED
    assert body.error_code is None
    assert body.citations
    assert HEX_REQUEST_ID_PATTERN.fullmatch(body.request_id)
    assert body.meta.retrieval_mode is RetrievalMode.HYBRID
    assert body.meta.model_name == indexed_settings.generation.base.endpoint.model_name
    assert body.meta.model_role is ModelRole.BASE
    assert body.meta.prompt_version
    assert body.meta.latency_ms is not None


@pytest.mark.parametrize("mode", list(RetrievalMode))
def test_post_user_query_reports_the_requested_retrieval_mode(
    indexed_settings: Settings, mode: RetrievalMode
) -> None:
    client = ApiTestClient(create_api_app(indexed_settings))
    body = post_question(client, mode=mode.value)
    assert body.status is AnswerStatus.ANSWERED
    assert body.meta.retrieval_mode is mode


def test_post_user_query_gives_each_question_a_new_request_id(
    indexed_settings: Settings,
) -> None:
    client = ApiTestClient(create_api_app(indexed_settings))
    first_body = post_question(client)
    second_body = post_question(client)
    assert first_body.request_id != second_body.request_id


def test_post_user_query_response_passes_the_contract_checks(
    indexed_settings: Settings,
) -> None:
    client = ApiTestClient(create_api_app(indexed_settings))
    http_response = client.post(USER_QUERY_PATH, {"question": SAMPLE_QUESTION})
    body = QueryResponse.model_validate_json(http_response.text)
    assert body.model_dump(mode="json") == http_response.json()
    assert body.status is AnswerStatus.ANSWERED
    assert {citation.source_id for citation in body.citations} == {"S1"}


def test_post_user_query_abstains_when_no_context_fits_the_budget(
    app_environment: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    transport = FakeChatTransport(replies=[build_json_reply()])
    install_chat_transport(monkeypatch, transport)
    settings = prepare_indexed_settings(
        monkeypatch, {**app_environment, **NO_CONTEXT_ENVIRONMENT}
    )
    body = post_question(ApiTestClient(create_api_app(settings)))
    assert body.status is AnswerStatus.ABSTAINED
    assert body.citations == []
    assert transport.received_requests == []


def test_post_user_query_answers_400_invalid_input_for_question_over_embedder_limit(
    indexed_settings: Settings,
) -> None:
    client = ApiTestClient(create_api_app(indexed_settings))
    http_response = client.post(USER_QUERY_PATH, {"question": OVER_LIMIT_QUESTION})
    assert http_response.status_code == HTTPStatus.BAD_REQUEST
    body = QueryResponse.model_validate_json(http_response.text)
    assert body.status is AnswerStatus.ERROR
    assert body.error_code is ErrorCode.INVALID_INPUT


@pytest.mark.parametrize(
    "request_body",
    [
        pytest.param({"question": ""}, id="empty-question"),
        pytest.param({"question": "   "}, id="blank-question"),
        pytest.param({"question": "가" * 501}, id="over-500-characters"),
        pytest.param({}, id="missing-question"),
        pytest.param(
            {"question": SAMPLE_QUESTION, "retrieval_mode": "unknown"},
            id="unknown-mode",
        ),
        pytest.param(
            {"question": SAMPLE_QUESTION, "session_id": "short"}, id="bad-session-id"
        ),
        pytest.param({"question": SAMPLE_QUESTION, "extra": 1}, id="extra-field"),
    ],
)
def test_post_user_query_rejects_invalid_body_with_422_without_calling_the_service(
    request_body: dict[str, str | int],
) -> None:
    service = StubAnswerService(build_stub_response(AnswerStatus.ANSWERED))
    client = ApiTestClient(
        assemble_api_app(
            build_ready_readiness(service),
            RequestContextFactory(NoopTraceRecorder()),
            NoSessionStore(),
        )
    )
    http_response = client.post(USER_QUERY_PATH, request_body)
    assert http_response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY
    assert service.received_requests == []


def test_post_user_query_accepts_a_question_of_exactly_500_characters() -> None:
    client = build_stub_client(build_stub_response(AnswerStatus.ANSWERED))
    http_response = client.post(USER_QUERY_PATH, {"question": "가" * 500})
    assert http_response.status_code == HTTPStatus.OK


def test_post_user_query_answers_503_index_not_ready_without_calling_the_model(
    app_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    transport = FakeChatTransport(replies=[build_json_reply()])
    install_chat_transport(monkeypatch, transport)
    client = ApiTestClient(create_api_app(app_settings))
    http_response = client.post(USER_QUERY_PATH, {"question": SAMPLE_QUESTION})
    assert http_response.status_code == HTTPStatus.SERVICE_UNAVAILABLE
    body = QueryResponse.model_validate_json(http_response.text)
    assert body.status is AnswerStatus.ERROR
    assert body.error_code is ErrorCode.INDEX_NOT_READY
    assert body.citations == []
    assert transport.received_requests == []


def test_post_user_query_not_ready_response_keeps_the_requested_mode(
    app_settings: Settings,
) -> None:
    client = ApiTestClient(create_api_app(app_settings))
    http_response = client.post(
        USER_QUERY_PATH,
        {"question": SAMPLE_QUESTION, "retrieval_mode": "naive"},
    )
    body = QueryResponse.model_validate_json(http_response.text)
    assert body.meta.retrieval_mode is RetrievalMode.NAIVE


@pytest.mark.parametrize("error_code", list(ErrorCode))
def test_post_user_query_maps_every_error_code_to_the_status_table(
    error_code: ErrorCode,
) -> None:
    client = build_stub_client(build_stub_response(AnswerStatus.ERROR, error_code))
    http_response = client.post(USER_QUERY_PATH, {"question": SAMPLE_QUESTION})
    expected_status = ERROR_HTTP_STATUS.get(error_code, HTTP_INTERNAL_SERVER_ERROR)
    assert http_response.status_code == expected_status
    body = QueryResponse.model_validate_json(http_response.text)
    assert body.status is AnswerStatus.ERROR
    assert body.error_code is error_code


@pytest.mark.parametrize(
    "status",
    [AnswerStatus.ANSWERED, AnswerStatus.NEEDS_CLARIFICATION, AnswerStatus.ABSTAINED],
)
def test_post_user_query_answers_200_for_every_handled_status(
    status: AnswerStatus,
) -> None:
    client = build_stub_client(build_stub_response(status))
    http_response = client.post(USER_QUERY_PATH, {"question": SAMPLE_QUESTION})
    assert http_response.status_code == HTTPStatus.OK
    assert QueryResponse.model_validate_json(http_response.text).status is status


@pytest.mark.parametrize(
    ("transport", "expected_status", "expected_code"),
    [
        pytest.param(
            TimeoutChatTransport(), 504, ErrorCode.MODEL_TIMEOUT, id="model-timeout"
        ),
        pytest.param(
            FakeChatTransport(replies=[build_json_reply(source_ids=("S99",))]),
            502,
            ErrorCode.OUTPUT_INVALID,
            id="output-invalid",
        ),
    ],
)
def test_post_user_query_maps_failures_of_the_real_service_to_http_status(
    indexed_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    transport: ChatTransport,
    expected_status: int,
    expected_code: ErrorCode,
) -> None:
    install_chat_transport(monkeypatch, transport)
    client = ApiTestClient(create_api_app(indexed_settings))
    http_response = client.post(USER_QUERY_PATH, {"question": SAMPLE_QUESTION})
    assert http_response.status_code == expected_status
    assert QueryResponse.model_validate_json(http_response.text).error_code is (
        expected_code
    )


def test_post_user_query_fills_meta_trace_id_and_records_the_whole_trace() -> None:
    harness = build_service_harness()
    client = ApiTestClient(
        assemble_api_app(
            build_ready_readiness(harness.service),
            RequestContextFactory(harness.recorder),
            NoSessionStore(),
        )
    )
    http_response = client.post(USER_QUERY_PATH, {"question": SAMPLE_QUESTION})
    body = QueryResponse.model_validate_json(http_response.text)
    assert body.status is AnswerStatus.ANSWERED
    assert body.meta.trace_id == "trace-1"
    assert [name for name, _ in harness.recorder.calls] == [
        "open",
        "retrieval",
        "model_input",
        "model_response",
        "close",
    ]
    assert all(trace_id == "trace-1" for _, trace_id in harness.recorder.calls[1:])


def test_post_user_query_proceeds_when_the_trace_cannot_be_opened() -> None:
    harness = build_service_harness()
    client = ApiTestClient(
        assemble_api_app(
            build_ready_readiness(harness.service),
            RequestContextFactory(NoopTraceRecorder()),
            NoSessionStore(),
        )
    )
    http_response = client.post(USER_QUERY_PATH, {"question": SAMPLE_QUESTION})
    body = QueryResponse.model_validate_json(http_response.text)
    assert http_response.status_code == HTTPStatus.OK
    assert body.status is AnswerStatus.ANSWERED
    assert body.meta.trace_id is None


def test_post_user_query_leaves_no_question_or_answer_text_in_the_logs(
    indexed_settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    client = ApiTestClient(create_api_app(indexed_settings))
    http_response = client.post(USER_QUERY_PATH, {"question": UNIQUE_QUESTION})
    body = QueryResponse.model_validate_json(http_response.text)
    assert body.status is AnswerStatus.ANSWERED
    assert any("질문 처리" in message for message in caplog.messages)
    assert UNIQUE_QUESTION_WORD not in caplog.text
    assert body.answer not in caplog.text


def test_post_user_query_leaves_no_question_text_in_the_logs_on_failure(
    indexed_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    install_chat_transport(monkeypatch, TimeoutChatTransport())
    caplog.set_level(logging.DEBUG)
    client = ApiTestClient(create_api_app(indexed_settings))
    http_response = client.post(USER_QUERY_PATH, {"question": UNIQUE_QUESTION})
    assert http_response.status_code == HTTPStatus.GATEWAY_TIMEOUT
    assert UNIQUE_QUESTION_WORD not in caplog.text
