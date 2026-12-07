import json
from collections.abc import Callable

import httpx
import pytest
from pydantic import SecretStr

from kant4.model_client.transports import (
    ChatAuthenticationError,
    ChatReply,
    ChatRequest,
    HttpChatTransport,
    build_openai_chat_body,
)
from kant4.shared_model.types import ChatMessage

SAMPLE_CREDENTIAL = "sample-token-value"
SAMPLE_BASE_URL = "https://api.openai.invalid"
SAMPLE_MODEL = "judge-model"
SAMPLE_TIMEOUT_SECONDS = 4.5
SAMPLE_MAX_NEW_TOKENS = 512
SAMPLE_TEMPERATURE = 0.2
HTTP_OK = 200
HTTP_UNAUTHORIZED = 401
ANSWER_TEXT = "채점 응답"

Handler = Callable[[httpx.Request], httpx.Response]


def build_request(
    do_sample: bool = False,
    temperature: float | None = None,
    stop_tokens: tuple[str, ...] = (),
) -> ChatRequest:
    return ChatRequest(
        model_name=SAMPLE_MODEL,
        messages=(
            ChatMessage(role="system", content="시스템"),
            ChatMessage(role="user", content="질문"),
        ),
        do_sample=do_sample,
        temperature=temperature,
        max_new_tokens=SAMPLE_MAX_NEW_TOKENS,
        stop_tokens=stop_tokens,
        timeout_seconds=SAMPLE_TIMEOUT_SECONDS,
    )


def build_completion_response() -> httpx.Response:
    return httpx.Response(
        HTTP_OK,
        json={
            "choices": [
                {
                    "message": {"role": "assistant", "content": ANSWER_TEXT},
                    "finish_reason": "stop",
                }
            ]
        },
    )


class RequestRecorder:
    def __init__(self, handler: Handler) -> None:
        self.handler = handler
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.handler(request)


async def skip_sleep(seconds: float) -> None:
    return None


def build_openai_transport(recorder: RequestRecorder) -> HttpChatTransport:
    return HttpChatTransport(
        base_url=SAMPLE_BASE_URL,
        api_token=SecretStr(SAMPLE_CREDENTIAL),
        http_transport=httpx.MockTransport(recorder),
        sleep_seconds=skip_sleep,
        build_body=build_openai_chat_body,
    )


def read_body(request: httpx.Request) -> dict[str, object]:
    body: dict[str, object] = json.loads(request.content)
    return body


def test_build_openai_chat_body_uses_openai_fields_only() -> None:
    assert build_openai_chat_body(build_request()) == {
        "model": SAMPLE_MODEL,
        "messages": [
            {"role": "system", "content": "시스템"},
            {"role": "user", "content": "질문"},
        ],
        "max_completion_tokens": SAMPLE_MAX_NEW_TOKENS,
    }


@pytest.mark.parametrize("do_sample", [False, True])
def test_build_openai_chat_body_omits_temperature_without_value(
    do_sample: bool,
) -> None:
    body = build_openai_chat_body(build_request(do_sample=do_sample))
    assert "temperature" not in body


@pytest.mark.parametrize("temperature", [0.0, SAMPLE_TEMPERATURE])
def test_build_openai_chat_body_passes_temperature_when_given(
    temperature: float,
) -> None:
    body = build_openai_chat_body(build_request(temperature=temperature))
    assert body["temperature"] == temperature


def test_build_openai_chat_body_passes_stop_tokens_only_when_present() -> None:
    with_stop = build_openai_chat_body(build_request(stop_tokens=("<end>",)))
    without_stop = build_openai_chat_body(build_request())
    assert with_stop["stop"] == ["<end>"]
    assert "stop" not in without_stop


async def test_send_chat_request_posts_openai_body_through_http_transport() -> None:
    recorder = RequestRecorder(lambda request: build_completion_response())
    transport = build_openai_transport(recorder)
    reply = await transport.send_chat_request(build_request())
    sent = recorder.requests[0]
    body = read_body(sent)
    assert str(sent.url) == f"{SAMPLE_BASE_URL}/v1/chat/completions"
    assert sent.headers["Authorization"] == f"Bearer {SAMPLE_CREDENTIAL}"
    assert "chat_template_kwargs" not in body
    assert "top_p" not in body
    assert "max_tokens" not in body
    assert body["max_completion_tokens"] == SAMPLE_MAX_NEW_TOKENS
    assert reply == ChatReply(text=ANSWER_TEXT, finish_reason="stop")


async def test_send_chat_request_keeps_http_error_translation_for_openai_body() -> None:
    recorder = RequestRecorder(lambda request: httpx.Response(HTTP_UNAUTHORIZED))
    transport = build_openai_transport(recorder)
    with pytest.raises(ChatAuthenticationError):
        await transport.send_chat_request(build_request())
    assert len(recorder.requests) == 1
