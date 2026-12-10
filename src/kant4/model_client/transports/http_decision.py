from collections.abc import Awaitable, Callable

import httpx
from pydantic import SecretStr

from kant4.model_client.transports.decision_attempt import (
    build_decision_status_failure,
    build_decision_transport_failure,
)
from kant4.model_client.transports.decision_response import parse_decision_reply
from kant4.model_client.transports.errors import log_decision_failure
from kant4.model_client.transports.http_attempt import (
    MAX_ATTEMPTS,
    HttpAttemptFailedError,
    calculate_retry_delay_seconds,
)
from kant4.model_client.transports.http_chat import (
    CONNECT_TIMEOUT_SECONDS,
    sleep_with_event_loop,
)
from kant4.model_client.transports.types import DecisionReply, DecisionRequest
from kant4.shared_model.errors import InvalidInputError

SEND_ACTION = "send_decision_request"
QUESTION_KEY = "has_company"
YES_NO_QUESTION_TYPE = "noul"


def build_decision_body(request: DecisionRequest) -> dict[str, object]:
    question = request.question
    question_body: dict[str, object] = {
        "type": YES_NO_QUESTION_TYPE,
        "instructions": question.instructions,
    }
    criteria: dict[str, str] = {}
    if question.true_criterion is not None:
        criteria["true"] = question.true_criterion
    if question.false_criterion is not None:
        criteria["false"] = question.false_criterion
    if criteria:
        question_body["criteria"] = criteria
    return {
        "model": request.model_name,
        "state": request.state_text,
        "questions": {QUESTION_KEY: question_body},
    }


def build_decision_timeout(request: DecisionRequest) -> httpx.Timeout:
    return httpx.Timeout(
        request.timeout_seconds,
        connect=min(CONNECT_TIMEOUT_SECONDS, request.timeout_seconds),
    )


class HttpDecisionTransport:
    def __init__(
        self,
        decisions_url: str,
        api_token: SecretStr,
        http_transport: httpx.AsyncBaseTransport | None = None,
        sleep_seconds: Callable[[float], Awaitable[None]] = sleep_with_event_loop,
    ) -> None:
        if not decisions_url.strip():
            raise InvalidInputError("결정 모델 BASE_URL 값이 필요하다")
        if not api_token.get_secret_value():
            raise InvalidInputError("결정 모델 API_TOKEN 값이 필요하다")
        self._decisions_url = decisions_url.strip()
        self._api_token = api_token
        self._http_transport = http_transport
        self._sleep_seconds = sleep_seconds

    async def send_decision_request(self, request: DecisionRequest) -> DecisionReply:
        async with httpx.AsyncClient(
            transport=self._http_transport, follow_redirects=False
        ) as http_client:
            return await self._send_with_retry(http_client, request)

    async def _send_with_retry(
        self, http_client: httpx.AsyncClient, request: DecisionRequest
    ) -> DecisionReply:
        attempt = 0
        while True:
            attempt += 1
            try:
                return await self._send_once(http_client, request)
            except HttpAttemptFailedError as failed:
                log_decision_failure(
                    SEND_ACTION, failed.error, failed.status_code, attempt
                )
                if not failed.retryable or attempt >= MAX_ATTEMPTS:
                    raise failed.error from failed.__cause__
                await self._sleep_seconds(
                    calculate_retry_delay_seconds(attempt, failed.retry_after_seconds)
                )

    async def _send_once(
        self, http_client: httpx.AsyncClient, request: DecisionRequest
    ) -> DecisionReply:
        try:
            response = await http_client.post(
                self._decisions_url,
                headers={
                    "Authorization": f"Bearer {self._api_token.get_secret_value()}",
                    "Content-Type": "application/json",
                },
                json=build_decision_body(request),
                timeout=build_decision_timeout(request),
            )
        except httpx.TransportError as error:
            raise build_decision_transport_failure(error) from error
        if not response.is_success:
            raise build_decision_status_failure(
                response.status_code, response.headers.get("Retry-After")
            )
        return parse_decision_reply(
            response.content, response.status_code, QUESTION_KEY
        )
