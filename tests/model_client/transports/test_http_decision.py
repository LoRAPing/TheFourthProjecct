import json
import logging
from collections.abc import Callable

import httpx
import pytest
from pydantic import SecretStr

from kant4.model_client.transports import (
    DecisionAuthenticationError,
    DecisionConnectionError,
    DecisionRateLimitError,
    DecisionReply,
    DecisionRequest,
    DecisionRequestRejectedError,
    DecisionRequestTimeoutError,
    DecisionResponseFormatError,
    DecisionServerError,
    DecisionTransport,
    FakeDecisionTransport,
    HttpDecisionTransport,
)
from kant4.model_client.transports.http_attempt import (
    MAX_ATTEMPTS,
    MAX_RETRY_DELAY_SECONDS,
)
from kant4.model_client.transports.http_decision import QUESTION_KEY
from kant4.shared_model.errors import (
    InvalidInputError,
    ModelCallError,
    ModelTimeoutError,
    OutputInvalidError,
)
from kant4.shared_model.types import YesNoQuestion

SAMPLE_CREDENTIAL = "sample-token-value"
SAMPLE_URL = "https://api.sample.invalid/v1/decisions"
SAMPLE_MODEL = "typesafe/jev-1.14"
SAMPLE_TIMEOUT_SECONDS = 4.5
STATE_MARKER = "secret-state-marker"
HTTP_OK = 200
INPUT_TOKENS = 31
OUTPUT_TOKENS = 2
NOUL_VALUE = 0.04
CONFIDENCE_VALUE = 0.9
EXPECTED_BACKOFF_DELAYS = [1.0, 2.0]
RETRY_AFTER_SECONDS = 7
REQUESTS_AFTER_ONE_RETRY = 2
CONFIGURED_PROBABILITY = 0.2

Handler = Callable[[httpx.Request], httpx.Response]


def build_decision_response(
    answer: object = None, usage: object = None
) -> httpx.Response:
    body: dict[str, object] = {
        "model": "jev-1.14.0",
        "answers": {
            QUESTION_KEY: {"type": "noul", "noul": NOUL_VALUE}
            if answer is None
            else answer
        },
    }
    if usage is not None:
        body["usage"] = usage
    return httpx.Response(HTTP_OK, json=body)


def build_request(
    question: YesNoQuestion | None = None,
    timeout_seconds: float = SAMPLE_TIMEOUT_SECONDS,
) -> DecisionRequest:
    return DecisionRequest(
        model_name=SAMPLE_MODEL,
        state_text=STATE_MARKER,
        question=YesNoQuestion(
            instructions="지시", true_criterion="참 기준", false_criterion="거짓 기준"
        )
        if question is None
        else question,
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
    counter: CallCounter, sleeper: SleepRecorder | None = None
) -> HttpDecisionTransport:
    return HttpDecisionTransport(
        decisions_url=SAMPLE_URL,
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


async def test_send_decision_request_posts_decision_body_and_headers() -> None:
    counter = always_respond(build_decision_response())
    reply = await build_transport(counter).send_decision_request(build_request())
    sent = counter.requests[0]
    assert sent.method == "POST"
    assert str(sent.url) == SAMPLE_URL
    assert sent.headers["Authorization"] == f"Bearer {SAMPLE_CREDENTIAL}"
    assert sent.headers["Content-Type"] == "application/json"
    assert read_body(sent) == {
        "model": SAMPLE_MODEL,
        "state": STATE_MARKER,
        "questions": {
            QUESTION_KEY: {
                "type": "noul",
                "instructions": "지시",
                "criteria": {"true": "참 기준", "false": "거짓 기준"},
            }
        },
    }
    assert reply == DecisionReply(yes_probability=NOUL_VALUE)


async def test_send_decision_request_omits_criteria_when_not_given() -> None:
    counter = always_respond(build_decision_response())
    request = build_request(YesNoQuestion(instructions="지시"))
    await build_transport(counter).send_decision_request(request)
    question_body = read_body(counter.requests[0])["questions"]
    assert isinstance(question_body, dict)
    assert question_body[QUESTION_KEY] == {"type": "noul", "instructions": "지시"}


async def test_send_decision_request_keeps_the_state_out_of_instructions() -> None:
    counter = always_respond(build_decision_response())
    await build_transport(counter).send_decision_request(build_request())
    body = read_body(counter.requests[0])
    assert body["state"] == STATE_MARKER
    assert STATE_MARKER not in json.dumps(body["questions"])


async def test_send_decision_request_reads_usage_tokens() -> None:
    usage = {"input_tokens": INPUT_TOKENS, "output_tokens": OUTPUT_TOKENS}
    counter = always_respond(build_decision_response(usage=usage))
    reply = await build_transport(counter).send_decision_request(build_request())
    assert reply.input_tokens == INPUT_TOKENS
    assert reply.output_tokens == OUTPUT_TOKENS


@pytest.mark.parametrize(
    "usage", [None, {}, {"input_tokens": "3", "output_tokens": True}, "weird", []]
)
async def test_send_decision_request_returns_none_tokens_without_usable_usage(
    usage: object,
) -> None:
    counter = always_respond(build_decision_response(usage=usage))
    reply = await build_transport(counter).send_decision_request(build_request())
    assert reply.input_tokens is None
    assert reply.output_tokens is None


async def test_send_decision_request_ignores_confidence_from_openrouter() -> None:
    answer = {"type": "noul", "noul": 1, "confidence": CONFIDENCE_VALUE}
    counter = always_respond(build_decision_response(answer=answer))
    reply = await build_transport(counter).send_decision_request(build_request())
    assert reply.yes_probability == 1.0


@pytest.mark.parametrize("noul_value", [0, 0.0, 0.5, 1, 1.0])
async def test_send_decision_request_accepts_boundary_probabilities(
    noul_value: float,
) -> None:
    answer = {"type": "noul", "noul": noul_value}
    counter = always_respond(build_decision_response(answer=answer))
    reply = await build_transport(counter).send_decision_request(build_request())
    assert reply.yes_probability == float(noul_value)


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(HTTP_OK, content=b"not json"),
        httpx.Response(HTTP_OK, json={}),
        httpx.Response(HTTP_OK, json={"answers": []}),
        httpx.Response(HTTP_OK, json={"answers": {}}),
        httpx.Response(HTTP_OK, json={"answers": {"other": {"type": "noul"}}}),
        httpx.Response(HTTP_OK, json={"answers": {QUESTION_KEY: "yes"}}),
        build_decision_response(answer={"type": "refusal", "refusal": "거절"}),
        build_decision_response(answer={"type": "noul"}),
        build_decision_response(answer={"noul": 0.5}),
        build_decision_response(answer={"type": "choice", "noul": 0.5}),
        build_decision_response(answer={"type": "noul", "noul": "0.5"}),
        build_decision_response(answer={"type": "noul", "noul": True}),
        build_decision_response(answer={"type": "noul", "noul": 1.01}),
        build_decision_response(answer={"type": "noul", "noul": -0.01}),
    ],
)
async def test_send_decision_request_rejects_malformed_response_without_retry(
    response: httpx.Response,
) -> None:
    counter = always_respond(response)
    with pytest.raises(DecisionResponseFormatError) as raised:
        await build_transport(counter).send_decision_request(build_request())
    assert isinstance(raised.value, OutputInvalidError)
    assert len(counter.requests) == 1


@pytest.mark.parametrize("status_code", [401, 403])
async def test_send_decision_request_fails_authentication_without_retry(
    status_code: int,
) -> None:
    counter = always_respond(httpx.Response(status_code))
    with pytest.raises(DecisionAuthenticationError):
        await build_transport(counter).send_decision_request(build_request())
    assert len(counter.requests) == 1


@pytest.mark.parametrize("status_code", [400, 402, 404, 409, 413, 422])
async def test_send_decision_request_rejects_client_errors_without_retry(
    status_code: int,
) -> None:
    counter = always_respond(httpx.Response(status_code))
    sleeper = SleepRecorder()
    with pytest.raises(DecisionRequestRejectedError):
        await build_transport(counter, sleeper).send_decision_request(build_request())
    assert len(counter.requests) == 1
    assert sleeper.delays == []


@pytest.mark.parametrize(
    ("status_code", "error_type"),
    [
        (429, DecisionRateLimitError),
        (500, DecisionServerError),
        (502, DecisionServerError),
        (503, DecisionServerError),
        (524, DecisionServerError),
    ],
)
async def test_send_decision_request_retries_busy_statuses_until_the_limit(
    status_code: int, error_type: type[ModelCallError]
) -> None:
    counter = always_respond(httpx.Response(status_code))
    sleeper = SleepRecorder()
    with pytest.raises(error_type):
        await build_transport(counter, sleeper).send_decision_request(build_request())
    assert len(counter.requests) == MAX_ATTEMPTS
    assert sleeper.delays == EXPECTED_BACKOFF_DELAYS


async def test_send_decision_request_returns_the_reply_after_a_retry() -> None:
    counter = build_sequence(httpx.Response(503), build_decision_response())
    reply = await build_transport(counter).send_decision_request(build_request())
    assert len(counter.requests) == REQUESTS_AFTER_ONE_RETRY
    assert reply.yes_probability == NOUL_VALUE


async def test_send_decision_request_waits_for_retry_after_up_to_the_cap() -> None:
    first = httpx.Response(429, headers={"Retry-After": str(RETRY_AFTER_SECONDS)})
    second = httpx.Response(
        429, headers={"Retry-After": str(int(MAX_RETRY_DELAY_SECONDS) * 5)}
    )
    counter = build_sequence(first, second, build_decision_response())
    sleeper = SleepRecorder()
    await build_transport(counter, sleeper).send_decision_request(build_request())
    assert sleeper.delays == [float(RETRY_AFTER_SECONDS), MAX_RETRY_DELAY_SECONDS]


def raise_timeout(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("timed out", request=request)


def raise_connect_error(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("refused", request=request)


async def test_send_decision_request_retries_timeouts_then_raises_timeout_error() -> (
    None
):
    counter = CallCounter(raise_timeout)
    with pytest.raises(DecisionRequestTimeoutError) as raised:
        await build_transport(counter).send_decision_request(build_request())
    assert isinstance(raised.value, ModelTimeoutError)
    assert len(counter.requests) == MAX_ATTEMPTS


async def test_send_decision_request_retries_connection_errors() -> None:
    counter = CallCounter(raise_connect_error)
    with pytest.raises(DecisionConnectionError):
        await build_transport(counter).send_decision_request(build_request())
    assert len(counter.requests) == MAX_ATTEMPTS


async def test_send_decision_request_sends_the_timeout_to_the_http_client() -> None:
    timeouts: list[object] = []

    def capture_timeout(request: httpx.Request) -> httpx.Response:
        timeouts.append(request.extensions["timeout"])
        return build_decision_response()

    transport = build_transport(CallCounter(capture_timeout))
    await transport.send_decision_request(build_request())
    assert timeouts == [
        {
            "connect": min(SAMPLE_TIMEOUT_SECONDS, 5.0),
            "read": SAMPLE_TIMEOUT_SECONDS,
            "write": SAMPLE_TIMEOUT_SECONDS,
            "pool": SAMPLE_TIMEOUT_SECONDS,
        }
    ]


async def test_failure_log_names_the_error_without_secrets(
    caplog: pytest.LogCaptureFixture,
) -> None:
    counter = always_respond(httpx.Response(401))
    with caplog.at_level(logging.WARNING), pytest.raises(DecisionAuthenticationError):
        await build_transport(counter).send_decision_request(build_request())
    assert "send_decision_request" in caplog.text
    assert "DecisionAuthenticationError" in caplog.text
    assert SAMPLE_CREDENTIAL not in caplog.text
    assert STATE_MARKER not in caplog.text


@pytest.mark.parametrize(
    ("decisions_url", "api_token"),
    [("  ", SAMPLE_CREDENTIAL), (SAMPLE_URL, "")],
)
def test_http_decision_transport_requires_url_and_token(
    decisions_url: str, api_token: str
) -> None:
    with pytest.raises(InvalidInputError):
        HttpDecisionTransport(decisions_url, SecretStr(api_token))


async def test_fake_decision_transport_always_answers_yes_by_default() -> None:
    transport = FakeDecisionTransport()
    assert isinstance(transport, DecisionTransport)
    reply = await transport.send_decision_request(build_request())
    assert reply == DecisionReply(yes_probability=1.0)
    assert transport.received_requests == [build_request()]


async def test_fake_decision_transport_returns_the_configured_probability() -> None:
    reply = await FakeDecisionTransport(CONFIGURED_PROBABILITY).send_decision_request(
        build_request()
    )
    assert reply.yes_probability == CONFIGURED_PROBABILITY
