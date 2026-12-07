import json

import httpx
import pytest
from pydantic import SecretStr

from kant4.model_client import factory
from kant4.model_client.factory import create_chat_transport, create_judge
from kant4.model_client.transports import (
    ChatBodyBuilder,
    ChatRequest,
    HttpChatTransport,
)
from kant4.model_client.transports.http_chat import build_chat_body
from kant4.shared_model.errors import InvalidInputError
from kant4.shared_model.types import ChatMessage, ModelRole
from kant4.util import ChatModelSettings, ModelEndpointSettings, Settings, TransportKind

SAMPLE_BASE_URL = "https://api.openai.invalid"
SAMPLE_MODEL = "judge-model"
SAMPLE_CREDENTIAL = "sample-value"
SAMPLE_MAX_NEW_TOKENS = 64
SAMPLE_TIMEOUT_SECONDS = 3.0
HTTP_OK = 200


def build_openai_chat_settings(
    base_url: str | None = SAMPLE_BASE_URL,
    api_token: SecretStr | None = None,
) -> ChatModelSettings:
    return ChatModelSettings(
        endpoint=ModelEndpointSettings(
            transport=TransportKind.OPENAI,
            base_url=base_url,
            model_name=SAMPLE_MODEL,
            api_token=api_token,
        )
    )


def build_request() -> ChatRequest:
    return ChatRequest(
        model_name=SAMPLE_MODEL,
        messages=(ChatMessage(role="user", content="질문"),),
        do_sample=False,
        temperature=None,
        max_new_tokens=SAMPLE_MAX_NEW_TOKENS,
        stop_tokens=(),
        timeout_seconds=SAMPLE_TIMEOUT_SECONDS,
    )


def build_completion_response(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        HTTP_OK,
        json={
            "choices": [
                {
                    "message": {"role": "assistant", "content": "답"},
                    "finish_reason": "stop",
                }
            ]
        },
    )


@pytest.mark.parametrize("role", list(ModelRole))
def test_create_chat_transport_builds_http_transport_for_openai_kind(
    role: ModelRole,
) -> None:
    settings = build_openai_chat_settings(api_token=SecretStr(SAMPLE_CREDENTIAL))
    assert isinstance(create_chat_transport(settings, role), HttpChatTransport)


async def test_create_chat_transport_sends_openai_body_for_openai_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent_requests: list[httpx.Request] = []

    def record_and_respond(request: httpx.Request) -> httpx.Response:
        sent_requests.append(request)
        return build_completion_response(request)

    def build_mocked_transport(
        base_url: str,
        api_token: SecretStr,
        build_body: ChatBodyBuilder = build_chat_body,
    ) -> HttpChatTransport:
        return HttpChatTransport(
            base_url=base_url,
            api_token=api_token,
            http_transport=httpx.MockTransport(record_and_respond),
            build_body=build_body,
        )

    monkeypatch.setattr(factory, "HttpChatTransport", build_mocked_transport)
    settings = build_openai_chat_settings(api_token=SecretStr(SAMPLE_CREDENTIAL))
    transport = create_chat_transport(settings, ModelRole.JUDGE)
    await transport.send_chat_request(build_request())
    body: dict[str, object] = json.loads(sent_requests[0].content)
    assert str(sent_requests[0].url) == f"{SAMPLE_BASE_URL}/v1/chat/completions"
    assert body["max_completion_tokens"] == SAMPLE_MAX_NEW_TOKENS
    assert "chat_template_kwargs" not in body
    assert "top_p" not in body
    assert "temperature" not in body


@pytest.mark.parametrize(
    ("role", "base_url", "api_token", "missing_name"),
    [
        (ModelRole.JUDGE, None, SecretStr("v"), "JUDGE_BASE_URL"),
        (ModelRole.JUDGE, SAMPLE_BASE_URL, None, "JUDGE_API_TOKEN"),
        (ModelRole.BASE, None, SecretStr("v"), "GENERATION_BASE_BASE_URL"),
        (ModelRole.TUNED, SAMPLE_BASE_URL, None, "GENERATION_TUNED_API_TOKEN"),
    ],
)
def test_create_chat_transport_rejects_openai_without_required_setting(
    role: ModelRole,
    base_url: str | None,
    api_token: SecretStr | None,
    missing_name: str,
) -> None:
    settings = build_openai_chat_settings(base_url=base_url, api_token=api_token)
    with pytest.raises(InvalidInputError, match=missing_name):
        create_chat_transport(settings, role)


def test_create_judge_keeps_openai_model_name_in_model_ref() -> None:
    settings = Settings(
        judge=build_openai_chat_settings(api_token=SecretStr(SAMPLE_CREDENTIAL))
    )
    judge = create_judge(settings)
    assert judge.model_ref.role is ModelRole.JUDGE
    assert judge.model_ref.model_name == SAMPLE_MODEL
