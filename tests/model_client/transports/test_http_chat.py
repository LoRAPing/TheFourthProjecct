import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import httpx
import pytest
from pydantic import SecretStr

from kant4.model_client.transports import (
    ChatAuthenticationError,
    ChatConnectionError,
    ChatRateLimitError,
    ChatReply,
    ChatRequest,
    ChatRequestRejectedError,
    ChatRequestTimeoutError,
    ChatResponseFormatError,
    ChatServerBusyError,
    ChatServerError,
    HttpChatTransport,
    translate_transport_errors,
)
from kant4.model_client.transports.http_attempt import (
    MAX_ATTEMPTS,
    MAX_RETRY_DELAY_SECONDS,
)
from kant4.model_client.transports.http_chat import CONNECT_TIMEOUT_SECONDS
from kant4.shared_model.errors import (
    InvalidInputError,
    ModelCallError,
    ModelTimeoutError,
)
from kant4.shared_model.types import ChatMessage

SAMPLE_CREDENTIAL = "sample-token-value"
SAMPLE_BASE_URL = "https://sample.endpoints.huggingface.cloud"
SAMPLE_MODEL = "served-model"
SAMPLE_TIMEOUT_SECONDS = 4.5
SAMPLE_MAX_NEW_TOKENS = 256
SAMPLE_TEMPERATURE = 0.7
QUESTION_MARKER = "secret-question-marker"
ANSWER_MARKER = "secret-answer-marker"
RETRY_AFTER_SECONDS = 7
HTTP_OK = 200
USAGE_PROMPT_TOKENS = 12
USAGE_COMPLETION_TOKENS = 34
EXPECTED_BACKOFF_DELAYS = [1.0, 2.0]
REQUESTS_AFTER_ONE_RETRY = 2
SHORT_TIMEOUT_SECONDS = 1.5
LONG_TIMEOUT_SECONDS = 120.0

Handler = Callable[[httpx.Request], httpx.Response]


def build_completion_response(
    content: object = ANSWER_MARKER,
    finish_reason: object = "stop",
    usage: object = None,
) -> httpx.Response:
    choice: dict[str, object] = {
        "message": {"role": "assistant", "content": content},
        "finish_reason": finish_reason,
    }
    body: dict[str, object] = {"choices": [choice]}
    if usage is not None:
        body["usage"] = usage
    return httpx.Response(HTTP_OK, json=body)


def build_request(
    do_sample: bool = False,
    temperature: float | None = None,
    stop_tokens: tuple[str, ...] = (),
    timeout_seconds: float = SAMPLE_TIMEOUT_SECONDS,
) -> ChatRequest:
    return ChatRequest(
        model_name=SAMPLE_MODEL,
        messages=(
            ChatMessage(role="system", content="시스템"),
            ChatMessage(role="user", content=QUESTION_MARKER),
        ),
        do_sample=do_sample,
        temperature=temperature,
        max_new_tokens=SAMPLE_MAX_NEW_TOKENS,
        stop_tokens=stop_tokens,
        timeout_seconds=timeout_seconds,
    )


class SleepRecorder:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


class CallCounter:
    def __init__(self, handler: Handler) -> None:
        self.handler = handler
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.handler(request)


def build_transport(
    counter: CallCounter,
    sleeper: SleepRecorder | None = None,
    base_url: str = SAMPLE_BASE_URL,
) -> HttpChatTransport:
    return HttpChatTransport(
        base_url=base_url,
        api_token=SecretStr(SAMPLE_CREDENTIAL),
        http_transport=httpx.MockTransport(counter),
        sleep_seconds=SleepRecorder() if sleeper is None else sleeper,
    )


def read_body(request: httpx.Request) -> dict[str, object]:
    body: dict[str, object] = json.loads(request.content)
    return body


def always_respond(response: httpx.Response) -> CallCounter:
    return CallCounter(lambda request: response)


def build_sequence(*responses: httpx.Response) -> CallCounter:
    remaining = list(responses)
    return CallCounter(lambda request: remaining.pop(0))


async def test_send_chat_request_posts_openai_body_and_headers() -> None:
    counter = always_respond(build_completion_response())
    reply = await build_transport(counter).send_chat_request(build_request())
    sent = counter.requests[0]
    assert sent.method == "POST"
    assert str(sent.url) == f"{SAMPLE_BASE_URL}/v1/chat/completions"
    assert sent.headers["Authorization"] == f"Bearer {SAMPLE_CREDENTIAL}"
    assert read_body(sent) == {
        "model": SAMPLE_MODEL,
        "messages": [
            {"role": "system", "content": "시스템"},
            {"role": "user", "content": QUESTION_MARKER},
        ],
        "chat_template_kwargs": {"enable_thinking": False},
        "max_tokens": SAMPLE_MAX_NEW_TOKENS,
        "temperature": 0,
        "top_p": 1,
    }
    assert reply == ChatReply(text=ANSWER_MARKER, finish_reason="stop")


async def test_send_chat_request_normalizes_trailing_slash_in_base_url() -> None:
    counter = always_respond(build_completion_response())
    transport = build_transport(counter, base_url=SAMPLE_BASE_URL + "/")
    await transport.send_chat_request(build_request())
    assert str(counter.requests[0].url) == f"{SAMPLE_BASE_URL}/v1/chat/completions"


async def test_send_chat_request_uses_temperature_zero_when_not_sampling() -> None:
    counter = always_respond(build_completion_response())
    request = build_request(do_sample=False, temperature=SAMPLE_TEMPERATURE)
    await build_transport(counter).send_chat_request(request)
    assert read_body(counter.requests[0])["temperature"] == 0


async def test_send_chat_request_passes_temperature_when_sampling() -> None:
    counter = always_respond(build_completion_response())
    request = build_request(do_sample=True, temperature=SAMPLE_TEMPERATURE)
    await build_transport(counter).send_chat_request(request)
    assert read_body(counter.requests[0])["temperature"] == SAMPLE_TEMPERATURE


async def test_send_chat_request_omits_temperature_when_sampling_without_value() -> (
    None
):
    counter = always_respond(build_completion_response())
    await build_transport(counter).send_chat_request(build_request(do_sample=True))
    assert "temperature" not in read_body(counter.requests[0])


async def test_send_chat_request_passes_stop_tokens_only_when_present() -> None:
    counter = always_respond(build_completion_response())
    transport = build_transport(counter)
    await transport.send_chat_request(build_request(stop_tokens=("<end>", "###")))
    await transport.send_chat_request(build_request())
    assert read_body(counter.requests[0])["stop"] == ["<end>", "###"]
    assert "stop" not in read_body(counter.requests[1])


async def test_send_chat_request_does_not_strip_reply_text() -> None:
    counter = always_respond(build_completion_response(content="\n 답 \n"))
    reply = await build_transport(counter).send_chat_request(build_request())
    assert reply.text == "\n 답 \n"


async def test_send_chat_request_reads_length_finish_reason_and_usage() -> None:
    usage = {
        "prompt_tokens": USAGE_PROMPT_TOKENS,
        "completion_tokens": USAGE_COMPLETION_TOKENS,
        "total_tokens": USAGE_PROMPT_TOKENS + USAGE_COMPLETION_TOKENS,
    }
    counter = always_respond(
        build_completion_response(finish_reason="length", usage=usage)
    )
    reply = await build_transport(counter).send_chat_request(build_request())
    assert reply.finish_reason == "length"
    assert reply.input_tokens == USAGE_PROMPT_TOKENS
    assert reply.output_tokens == USAGE_COMPLETION_TOKENS


@pytest.mark.parametrize(
    "usage",
    [None, {}, {"prompt_tokens": "12", "completion_tokens": True}, "weird", []],
)
async def test_send_chat_request_returns_none_tokens_without_usable_usage(
    usage: object,
) -> None:
    counter = always_respond(build_completion_response(usage=usage))
    reply = await build_transport(counter).send_chat_request(build_request())
    assert reply.input_tokens is None
    assert reply.output_tokens is None


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(HTTP_OK, content=b"not json"),
        httpx.Response(HTTP_OK, json={"choices": []}),
        httpx.Response(HTTP_OK, json={}),
        httpx.Response(HTTP_OK, json={"choices": [{"finish_reason": "stop"}]}),
        httpx.Response(
            HTTP_OK, json={"choices": [{"message": {}, "finish_reason": "stop"}]}
        ),
        build_completion_response(content=""),
        build_completion_response(content=None),
        build_completion_response(content=123),
        build_completion_response(finish_reason="tool_calls"),
        build_completion_response(finish_reason=None),
    ],
)
async def test_send_chat_request_rejects_malformed_response_without_retry(
    response: httpx.Response,
) -> None:
    counter = always_respond(response)
    with pytest.raises(ChatResponseFormatError):
        await build_transport(counter).send_chat_request(build_request())
    assert len(counter.requests) == 1


@pytest.mark.parametrize("status_code", [401, 403])
async def test_send_chat_request_fails_authentication_without_retry(
    status_code: int,
) -> None:
    counter = always_respond(httpx.Response(status_code))
    with pytest.raises(ChatAuthenticationError):
        await build_transport(counter).send_chat_request(build_request())
    assert len(counter.requests) == 1


@pytest.mark.parametrize("status_code", [400, 413, 422])
async def test_send_chat_request_rejects_limit_errors_with_hint(
    status_code: int,
) -> None:
    counter = always_respond(httpx.Response(status_code))
    with pytest.raises(ChatRequestRejectedError, match="합계 한도") as raised:
        await build_transport(counter).send_chat_request(build_request())
    assert "2048" not in str(raised.value)
    assert len(counter.requests) == 1


@pytest.mark.parametrize("status_code", [404, 409])
async def test_send_chat_request_rejects_other_client_errors_without_retry(
    status_code: int,
) -> None:
    counter = always_respond(httpx.Response(status_code))
    with pytest.raises(ChatRequestRejectedError):
        await build_transport(counter).send_chat_request(build_request())
    assert len(counter.requests) == 1


@pytest.mark.parametrize(
    ("status_code", "error_type"),
    [(429, ChatRateLimitError), (503, ChatServerBusyError), (500, ChatServerError)],
)
async def test_send_chat_request_retries_then_raises_when_attempts_run_out(
    status_code: int, error_type: type[ModelCallError]
) -> None:
    counter = always_respond(httpx.Response(status_code))
    sleeper = SleepRecorder()
    with pytest.raises(error_type):
        await build_transport(counter, sleeper).send_chat_request(build_request())
    assert len(counter.requests) == MAX_ATTEMPTS
    assert sleeper.delays == EXPECTED_BACKOFF_DELAYS


@pytest.mark.parametrize("status_code", [429, 503])
async def test_send_chat_request_succeeds_after_retryable_status(
    status_code: int,
) -> None:
    counter = build_sequence(httpx.Response(status_code), build_completion_response())
    reply = await build_transport(counter).send_chat_request(build_request())
    assert reply.text == ANSWER_MARKER
    assert len(counter.requests) == REQUESTS_AFTER_ONE_RETRY


async def test_send_chat_request_honours_retry_after_seconds() -> None:
    counter = build_sequence(
        httpx.Response(503, headers={"Retry-After": str(RETRY_AFTER_SECONDS)}),
        build_completion_response(),
    )
    sleeper = SleepRecorder()
    await build_transport(counter, sleeper).send_chat_request(build_request())
    assert sleeper.delays == [float(RETRY_AFTER_SECONDS)]


async def test_send_chat_request_honours_retry_after_http_date() -> None:
    retry_at = datetime.now(UTC) + timedelta(seconds=RETRY_AFTER_SECONDS + 3)
    counter = build_sequence(
        httpx.Response(429, headers={"Retry-After": format_datetime(retry_at)}),
        build_completion_response(),
    )
    sleeper = SleepRecorder()
    await build_transport(counter, sleeper).send_chat_request(build_request())
    assert 0 < sleeper.delays[0] <= RETRY_AFTER_SECONDS + 3


async def test_send_chat_request_caps_retry_after_delay() -> None:
    counter = build_sequence(
        httpx.Response(503, headers={"Retry-After": "9999"}),
        build_completion_response(),
    )
    sleeper = SleepRecorder()
    await build_transport(counter, sleeper).send_chat_request(build_request())
    assert sleeper.delays == [MAX_RETRY_DELAY_SECONDS]


async def test_send_chat_request_does_not_follow_redirects() -> None:
    counter = always_respond(
        httpx.Response(302, headers={"Location": "https://other.invalid/"})
    )
    with pytest.raises(ChatRequestRejectedError):
        await build_transport(counter).send_chat_request(build_request())
    assert len(counter.requests) == 1


def raise_timeout(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("slow", request=request)


def raise_connect_error(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("down", request=request)


async def test_send_chat_request_raises_timeout_error_after_retries() -> None:
    counter = CallCounter(raise_timeout)
    with pytest.raises(ChatRequestTimeoutError) as raised:
        await build_transport(counter).send_chat_request(build_request())
    assert isinstance(raised.value, ModelTimeoutError)
    assert len(counter.requests) == MAX_ATTEMPTS


async def test_send_chat_request_raises_connection_error_after_retries() -> None:
    counter = CallCounter(raise_connect_error)
    with pytest.raises(ChatConnectionError):
        await build_transport(counter).send_chat_request(build_request())
    assert len(counter.requests) == MAX_ATTEMPTS


async def test_send_chat_request_passes_request_timeout_to_client() -> None:
    timeouts: list[dict[str, float | None]] = []

    def record_timeout(request: httpx.Request) -> httpx.Response:
        timeouts.append(dict(request.extensions["timeout"]))
        return build_completion_response()

    await build_transport(CallCounter(record_timeout)).send_chat_request(
        build_request(timeout_seconds=SHORT_TIMEOUT_SECONDS)
    )
    assert timeouts[0]["read"] == SHORT_TIMEOUT_SECONDS
    assert timeouts[0]["connect"] == SHORT_TIMEOUT_SECONDS


async def test_send_chat_request_keeps_connect_timeout_short() -> None:
    timeouts: list[dict[str, float | None]] = []

    def record_timeout(request: httpx.Request) -> httpx.Response:
        timeouts.append(dict(request.extensions["timeout"]))
        return build_completion_response()

    await build_transport(CallCounter(record_timeout)).send_chat_request(
        build_request(timeout_seconds=LONG_TIMEOUT_SECONDS)
    )
    assert timeouts[0]["read"] == LONG_TIMEOUT_SECONDS
    assert timeouts[0]["connect"] == CONNECT_TIMEOUT_SECONDS


async def test_send_chat_request_timeout_translates_to_model_timeout() -> None:
    counter = CallCounter(raise_timeout)
    with pytest.raises(ModelTimeoutError):
        with translate_transport_errors("생성"):
            await build_transport(counter).send_chat_request(build_request())


async def test_send_chat_request_logs_only_safe_fields(
    caplog: pytest.LogCaptureFixture,
) -> None:
    counter = always_respond(
        httpx.Response(503, content=f"{ANSWER_MARKER} {SAMPLE_CREDENTIAL}".encode())
    )
    with caplog.at_level(logging.WARNING):
        with pytest.raises(ChatServerBusyError) as raised:
            await build_transport(counter).send_chat_request(build_request())
    logged = caplog.text
    assert "action=send_chat_request" in logged
    assert "error=ChatServerBusyError" in logged
    assert "status=503" in logged
    assert "attempt=1" in logged
    for forbidden in (SAMPLE_CREDENTIAL, QUESTION_MARKER, ANSWER_MARKER, "huggingface"):
        assert forbidden not in logged
        assert forbidden not in str(raised.value)


async def test_send_chat_request_format_error_message_excludes_body() -> None:
    counter = always_respond(build_completion_response(finish_reason=ANSWER_MARKER))
    with pytest.raises(ChatResponseFormatError) as raised:
        await build_transport(counter).send_chat_request(build_request())
    assert ANSWER_MARKER not in str(raised.value)


@pytest.mark.parametrize(
    ("base_url", "api_token"), [("  ", SAMPLE_CREDENTIAL), (SAMPLE_BASE_URL, "")]
)
def test_http_chat_transport_rejects_missing_settings(
    base_url: str, api_token: str
) -> None:
    with pytest.raises(InvalidInputError):
        HttpChatTransport(base_url=base_url, api_token=SecretStr(api_token))
