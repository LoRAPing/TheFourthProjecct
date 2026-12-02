from http import HTTPStatus

import pytest
from pydantic import SecretStr

from kant4.app.api.factory import create_api_app
from kant4.observability import LangfuseTraceRecorder, create_trace_recorder
from kant4.shared_model.types import AnswerStatus, QueryResponse
from kant4.util import ObservabilitySettings, Settings
from tests.app.api.client import ApiTestClient
from tests.app.builders import install_chat_transport
from tests.model_client.failing_transports import TimeoutChatTransport
from tests.observability.fakes import FakeLangfuse, FakeLangfuseHub
from tests.rag.builders import SAMPLE_QUESTION

USER_QUERY_PATH = "/userquery"
ROOT_END_METHOD = "root/qa-query.end"
ROOT_UPDATE_METHOD = "root/qa-query.update"


def enable_observability(settings: Settings) -> Settings:
    observability = ObservabilitySettings(
        enabled=True,
        public_key=SecretStr("public-credential"),
        secret_key=SecretStr("private-credential"),
        host="https://trace.invalid",
    )
    return settings.model_copy(update={"observability": observability})


def post_question_and_read_response(settings: Settings) -> QueryResponse:
    client = ApiTestClient(create_api_app(settings))
    http_response = client.post(USER_QUERY_PATH, {"question": SAMPLE_QUESTION})
    assert http_response.status_code in {HTTPStatus.OK, HTTPStatus.GATEWAY_TIMEOUT}
    return QueryResponse.model_validate_json(http_response.text)


def find_call_methods(client: FakeLangfuse) -> list[str]:
    return [call.method for call in client.calls]


def test_user_query_closes_the_trace_the_api_opened_through_the_rag_recorder(
    indexed_settings: Settings, fake_langfuse_hub: FakeLangfuseHub
) -> None:
    settings = enable_observability(indexed_settings)
    response = post_question_and_read_response(settings)
    assert response.status is AnswerStatus.ANSWERED
    recorder = create_trace_recorder(settings)
    assert isinstance(recorder, LangfuseTraceRecorder)
    assert recorder.count_open_traces() == 0
    assert len(fake_langfuse_hub.clients) == 1
    call_methods = find_call_methods(fake_langfuse_hub.clients[0])
    assert call_methods.count(ROOT_END_METHOD) == 1
    assert "root/qa-query.start_observation" in call_methods


def test_user_query_marks_the_root_trace_as_error_when_the_model_times_out(
    indexed_settings: Settings,
    fake_langfuse_hub: FakeLangfuseHub,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_chat_transport(monkeypatch, TimeoutChatTransport())
    settings = enable_observability(indexed_settings)
    response = post_question_and_read_response(settings)
    assert response.status is AnswerStatus.ERROR
    recorder = create_trace_recorder(settings)
    assert isinstance(recorder, LangfuseTraceRecorder)
    assert recorder.count_open_traces() == 0
    root_updates = [
        call.arguments
        for call in fake_langfuse_hub.clients[0].calls
        if call.method == ROOT_UPDATE_METHOD
    ]
    assert root_updates[0]["level"] == "ERROR"
    assert root_updates[0]["status_message"] == "model_timeout"
    assert find_call_methods(fake_langfuse_hub.clients[0]).count(ROOT_END_METHOD) == 1


def test_user_query_still_answers_when_langfuse_client_cannot_be_created(
    indexed_settings: Settings, fake_langfuse_hub: FakeLangfuseHub
) -> None:
    fake_langfuse_hub.creation_error = RuntimeError("sdk refused to start")
    response = post_question_and_read_response(enable_observability(indexed_settings))
    assert response.status is AnswerStatus.ANSWERED
    assert fake_langfuse_hub.clients == []
