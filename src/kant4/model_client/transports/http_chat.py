import asyncio
from collections.abc import Awaitable, Callable

import httpx
from pydantic import SecretStr

from kant4.model_client.transports.chat_attempt import (
    build_status_failure,
    build_transport_failure,
)
from kant4.model_client.transports.chat_response import parse_chat_reply
from kant4.model_client.transports.errors import log_chat_failure
from kant4.model_client.transports.http_attempt import (
    MAX_ATTEMPTS,
    HttpAttemptFailedError,
    calculate_retry_delay_seconds,
)
from kant4.model_client.transports.types import ChatReply, ChatRequest
from kant4.shared_model.errors import InvalidInputError

SEND_ACTION = "send_chat_request"
CHAT_COMPLETIONS_PATH = "/v1/chat/completions"
CONNECT_TIMEOUT_SECONDS = 5.0
ENABLE_THINKING = False
TOP_P = 1

ChatBodyBuilder = Callable[[ChatRequest], dict[str, object]]


def build_chat_completions_url(base_url: str) -> str:
    return f"{base_url.rstrip('/')}{CHAT_COMPLETIONS_PATH}"


def build_chat_body(request: ChatRequest) -> dict[str, object]:
    body: dict[str, object] = {
        "model": request.model_name,
        "messages": [
            {"role": message.role, "content": message.content}
            for message in request.messages
        ],
        "chat_template_kwargs": {"enable_thinking": ENABLE_THINKING},
        "max_tokens": request.max_new_tokens,
        "top_p": TOP_P,
    }
    if not request.do_sample:
        body["temperature"] = 0
    elif request.temperature is not None:
        body["temperature"] = request.temperature
    if request.stop_tokens:
        body["stop"] = list(request.stop_tokens)
    return body


def build_timeout(request: ChatRequest) -> httpx.Timeout:
    return httpx.Timeout(
        request.timeout_seconds,
        connect=min(CONNECT_TIMEOUT_SECONDS, request.timeout_seconds),
    )


async def sleep_with_event_loop(seconds: float) -> None:
    await asyncio.sleep(seconds)


class HttpChatTransport:
    def __init__(
        self,
        base_url: str,
        api_token: SecretStr,
        http_transport: httpx.AsyncBaseTransport | None = None,
        sleep_seconds: Callable[[float], Awaitable[None]] = sleep_with_event_loop,
        build_body: ChatBodyBuilder = build_chat_body,
    ) -> None:
        if not base_url.strip():
            raise InvalidInputError("생성 모델 BASE_URL 값이 필요하다")
        if not api_token.get_secret_value():
            raise InvalidInputError("생성 모델 API_TOKEN 값이 필요하다")
        self._chat_completions_url = build_chat_completions_url(base_url.strip())
        self._api_token = api_token
        self._http_transport = http_transport
        self._sleep_seconds = sleep_seconds
        self._build_body = build_body

    async def send_chat_request(self, request: ChatRequest) -> ChatReply:
        async with httpx.AsyncClient(
            transport=self._http_transport, follow_redirects=False
        ) as http_client:
            return await self._send_with_retry(http_client, request)

    async def _send_with_retry(
        self, http_client: httpx.AsyncClient, request: ChatRequest
    ) -> ChatReply:
        attempt = 0
        while True:
            attempt += 1
            try:
                return await self._send_once(http_client, request)
            except HttpAttemptFailedError as failed:
                log_chat_failure(SEND_ACTION, failed.error, failed.status_code, attempt)
                if not failed.retryable or attempt >= MAX_ATTEMPTS:
                    raise failed.error from failed.__cause__
                await self._sleep_seconds(
                    calculate_retry_delay_seconds(attempt, failed.retry_after_seconds)
                )

    async def _send_once(
        self, http_client: httpx.AsyncClient, request: ChatRequest
    ) -> ChatReply:
        try:
            response = await http_client.post(
                self._chat_completions_url,
                headers={
                    "Authorization": f"Bearer {self._api_token.get_secret_value()}"
                },
                json=self._build_body(request),
                timeout=build_timeout(request),
            )
        except httpx.TransportError as error:
            raise build_transport_failure(error) from error
        if not response.is_success:
            raise build_status_failure(
                response.status_code, response.headers.get("Retry-After")
            )
        return parse_chat_reply(response.content, response.status_code)
