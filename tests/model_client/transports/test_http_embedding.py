import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import httpx
import pytest
from pydantic import SecretStr

from kant4.model_client.transports import (
    EmbeddingAuthenticationError,
    EmbeddingConnectionError,
    EmbeddingDimensionMismatchError,
    EmbeddingRateLimitError,
    EmbeddingRequest,
    EmbeddingRequestRejectedError,
    EmbeddingRequestTimeoutError,
    EmbeddingResponseFormatError,
    EmbeddingServerError,
    HttpEmbeddingTransport,
    translate_transport_errors,
)
from kant4.model_client.transports.http_attempt import (
    MAX_ATTEMPTS,
    MAX_RETRY_DELAY_SECONDS,
)
from kant4.model_client.transports.http_embedding import (
    MAX_ESTIMATED_TOKENS_PER_HTTP_REQUEST,
    MAX_TEXTS_PER_HTTP_REQUEST,
    estimate_token_count_by_utf8_byte_length,
    split_texts_into_batches,
)
from kant4.shared_model.errors import (
    InvalidInputError,
    ModelCallError,
    ModelTimeoutError,
)

SAMPLE_CREDENTIAL = "sample-token-value"
SAMPLE_BASE_URL = "https://embeddings.invalid/v1"
SAMPLE_MODEL = "text-embedding-3-small"
SAMPLE_DIMENSION = 3
SAMPLE_TIMEOUT_SECONDS = 4.5
RESPONSE_BODY_MARKER = "secret-response-body-marker"
RETRY_AFTER_SECONDS = 7
HTTP_OK = 200
HTTP_BAD_REQUEST = 400
HTTP_UNAUTHORIZED = 401
HTTP_FORBIDDEN = 403
HTTP_TOO_MANY_REQUESTS = 429
HTTP_SERVER_ERROR = 503
BATCHES_BEFORE_FAILURE = 2
HALF_LIMIT_BYTES = MAX_ESTIMATED_TOKENS_PER_HTTP_REQUEST // 2
LARGE_TEXT_BYTES = 100_000
LARGE_TEXT_COUNT = 5
SMALL_TEXT_COUNT = 5000
SMALL_TEXT_BYTES = 1
HANGUL_SYLLABLE_BYTES = 3
HANGUL_SYLLABLES_PER_TEXT = 50_000

Handler = Callable[[httpx.Request], httpx.Response]


def build_vector(seed: int) -> list[float]:
    return [float(seed), float(seed) + 0.5, float(seed) + 0.25]


def build_success_response(count: int) -> httpx.Response:
    items = [
        {"index": index, "embedding": build_vector(index)} for index in range(count)
    ]
    return httpx.Response(HTTP_OK, json={"data": items})


def build_request(*texts: str) -> EmbeddingRequest:
    return EmbeddingRequest(
        model_name=SAMPLE_MODEL, texts=texts, timeout_seconds=SAMPLE_TIMEOUT_SECONDS
    )


class SleepRecorder:
    def __init__(self) -> None:
        self.delays: list[float] = []

    def __call__(self, seconds: float) -> None:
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
) -> HttpEmbeddingTransport:
    return HttpEmbeddingTransport(
        base_url=base_url,
        api_token=SecretStr(SAMPLE_CREDENTIAL),
        dimension=SAMPLE_DIMENSION,
        http_client=httpx.Client(transport=httpx.MockTransport(counter)),
        sleep_seconds=SleepRecorder() if sleeper is None else sleeper,
    )


def read_input_texts(request: httpx.Request) -> list[str]:
    payload: dict[str, list[str]] = json.loads(request.content)
    return payload["input"]


def test_send_embedding_request_posts_openai_body_and_headers() -> None:
    counter = CallCounter(lambda request: build_success_response(2))
    transport = build_transport(counter)
    reply = transport.send_embedding_request(build_request("가", "나"))
    assert reply.vectors == [build_vector(0), build_vector(1)]
    sent = counter.requests[0]
    assert sent.method == "POST"
    assert str(sent.url) == f"{SAMPLE_BASE_URL}/embeddings"
    assert sent.headers["Authorization"] == f"Bearer {SAMPLE_CREDENTIAL}"
    assert json.loads(sent.content) == {
        "model": SAMPLE_MODEL,
        "input": ["가", "나"],
        "encoding_format": "float",
    }


def test_send_embedding_request_sorts_vectors_by_response_index() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        items = [
            {"index": 2, "embedding": build_vector(2)},
            {"index": 0, "embedding": build_vector(0)},
            {"index": 1, "embedding": build_vector(1)},
        ]
        return httpx.Response(HTTP_OK, json={"data": items})

    transport = build_transport(CallCounter(respond))
    reply = transport.send_embedding_request(build_request("a", "b", "c"))
    assert reply.vectors == [build_vector(0), build_vector(1), build_vector(2)]


@pytest.mark.parametrize(
    "base_url", [SAMPLE_BASE_URL, f"{SAMPLE_BASE_URL}/", f"{SAMPLE_BASE_URL}//"]
)
def test_send_embedding_request_normalizes_trailing_slash(base_url: str) -> None:
    counter = CallCounter(lambda request: build_success_response(1))
    build_transport(counter, base_url=base_url).send_embedding_request(
        build_request("a")
    )
    assert str(counter.requests[0].url) == f"{SAMPLE_BASE_URL}/embeddings"


def test_send_embedding_request_applies_request_timeout() -> None:
    counter = CallCounter(lambda request: build_success_response(1))
    build_transport(counter).send_embedding_request(build_request("a"))
    assert counter.requests[0].extensions["timeout"]["read"] == SAMPLE_TIMEOUT_SECONDS


def test_send_embedding_request_splits_large_input_in_order() -> None:
    total = MAX_TEXTS_PER_HTTP_REQUEST + 5

    def respond(request: httpx.Request) -> httpx.Response:
        texts = read_input_texts(request)
        items = [
            {"index": index, "embedding": [float(text), 0.0, 1.0]}
            for index, text in enumerate(texts)
        ]
        return httpx.Response(HTTP_OK, json={"data": items})

    counter = CallCounter(respond)
    texts = tuple(str(number) for number in range(total))
    reply = build_transport(counter).send_embedding_request(build_request(*texts))
    assert [len(read_input_texts(sent)) for sent in counter.requests] == [
        MAX_TEXTS_PER_HTTP_REQUEST,
        5,
    ]
    assert [vector[0] for vector in reply.vectors] == [float(n) for n in range(total)]


def test_send_embedding_request_rejects_vector_count_mismatch() -> None:
    counter = CallCounter(lambda request: build_success_response(1))
    with pytest.raises(EmbeddingResponseFormatError):
        build_transport(counter).send_embedding_request(build_request("a", "b"))
    assert len(counter.requests) == 1


def test_send_embedding_request_rejects_gap_in_response_index() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        items = [
            {"index": 0, "embedding": build_vector(0)},
            {"index": 5, "embedding": build_vector(1)},
        ]
        return httpx.Response(HTTP_OK, json={"data": items})

    with pytest.raises(EmbeddingResponseFormatError):
        build_transport(CallCounter(respond)).send_embedding_request(
            build_request("a", "b")
        )


def test_send_embedding_request_rejects_dimension_mismatch() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            HTTP_OK, json={"data": [{"index": 0, "embedding": [1.0, 2.0]}]}
        )

    counter = CallCounter(respond)
    with pytest.raises(EmbeddingDimensionMismatchError):
        build_transport(counter).send_embedding_request(build_request("a"))
    assert len(counter.requests) == 1


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(HTTP_OK, content=b"not json"),
        httpx.Response(HTTP_OK, json={"other": []}),
        httpx.Response(HTTP_OK, json={"data": [{"index": 0}]}),
        httpx.Response(HTTP_OK, json={"data": [{"embedding": [1.0, 2.0, 3.0]}]}),
    ],
    ids=["not-json", "missing-data", "missing-embedding", "missing-index"],
)
def test_send_embedding_request_rejects_malformed_response(
    response: httpx.Response,
) -> None:
    counter = CallCounter(lambda request: response)
    with pytest.raises(EmbeddingResponseFormatError):
        build_transport(counter).send_embedding_request(build_request("a"))
    assert len(counter.requests) == 1


@pytest.mark.parametrize("status_code", [HTTP_UNAUTHORIZED, HTTP_FORBIDDEN])
def test_send_embedding_request_raises_authentication_error_without_retry(
    status_code: int,
) -> None:
    counter = CallCounter(lambda request: httpx.Response(status_code))
    sleeper = SleepRecorder()
    with pytest.raises(EmbeddingAuthenticationError):
        build_transport(counter, sleeper).send_embedding_request(build_request("a"))
    assert len(counter.requests) == 1
    assert sleeper.delays == []


def test_send_embedding_request_raises_rejected_error_for_bad_request() -> None:
    counter = CallCounter(lambda request: httpx.Response(HTTP_BAD_REQUEST))
    with pytest.raises(EmbeddingRequestRejectedError):
        build_transport(counter).send_embedding_request(build_request("a"))
    assert len(counter.requests) == 1


def test_send_embedding_request_retries_rate_limit_and_honors_retry_after() -> None:
    responses = [
        httpx.Response(
            HTTP_TOO_MANY_REQUESTS, headers={"Retry-After": str(RETRY_AFTER_SECONDS)}
        ),
        build_success_response(1),
    ]
    counter = CallCounter(lambda request: responses.pop(0))
    sleeper = SleepRecorder()
    reply = build_transport(counter, sleeper).send_embedding_request(build_request("a"))
    assert reply.vectors == [build_vector(0)]
    assert sleeper.delays == [float(RETRY_AFTER_SECONDS)]


def test_send_embedding_request_caps_retry_after_at_maximum_delay() -> None:
    responses = [
        httpx.Response(HTTP_TOO_MANY_REQUESTS, headers={"Retry-After": "9999"}),
        build_success_response(1),
    ]
    sleeper = SleepRecorder()
    build_transport(
        CallCounter(lambda request: responses.pop(0)), sleeper
    ).send_embedding_request(build_request("a"))
    assert sleeper.delays == [MAX_RETRY_DELAY_SECONDS]


def test_send_embedding_request_exhausts_rate_limit_retries_with_backoff() -> None:
    counter = CallCounter(lambda request: httpx.Response(HTTP_TOO_MANY_REQUESTS))
    sleeper = SleepRecorder()
    with pytest.raises(EmbeddingRateLimitError):
        build_transport(counter, sleeper).send_embedding_request(build_request("a"))
    assert len(counter.requests) == MAX_ATTEMPTS
    assert sleeper.delays == [1.0, 2.0]


def test_send_embedding_request_exhausts_server_error_retries() -> None:
    counter = CallCounter(lambda request: httpx.Response(HTTP_SERVER_ERROR))
    with pytest.raises(EmbeddingServerError):
        build_transport(counter).send_embedding_request(build_request("a"))
    assert len(counter.requests) == MAX_ATTEMPTS


def test_send_embedding_request_retries_timeout_then_raises_timeout_error() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    counter = CallCounter(respond)
    with pytest.raises(EmbeddingRequestTimeoutError) as raised:
        build_transport(counter).send_embedding_request(build_request("a"))
    assert isinstance(raised.value, ModelTimeoutError)
    assert len(counter.requests) == MAX_ATTEMPTS


def test_send_embedding_request_retries_connection_error_then_raises() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    counter = CallCounter(respond)
    with pytest.raises(EmbeddingConnectionError):
        build_transport(counter).send_embedding_request(build_request("a"))
    assert len(counter.requests) == MAX_ATTEMPTS


def test_send_embedding_request_recovers_after_connection_error() -> None:
    attempts: list[int] = []

    def respond(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) == 1:
            raise httpx.ConnectError("refused", request=request)
        return build_success_response(1)

    reply = build_transport(CallCounter(respond)).send_embedding_request(
        build_request("a")
    )
    assert reply.vectors == [build_vector(0)]


def test_named_errors_keep_model_call_error_mapping() -> None:
    counter = CallCounter(lambda request: httpx.Response(HTTP_UNAUTHORIZED))
    with pytest.raises(ModelCallError):
        with translate_transport_errors("임베딩"):
            build_transport(counter).send_embedding_request(build_request("a"))


def test_failure_log_and_message_hide_token_and_bodies(
    caplog: pytest.LogCaptureFixture,
) -> None:
    counter = CallCounter(
        lambda request: httpx.Response(HTTP_SERVER_ERROR, text=RESPONSE_BODY_MARKER)
    )
    caplog.set_level(logging.WARNING)
    with pytest.raises(EmbeddingServerError) as raised:
        build_transport(counter).send_embedding_request(build_request("민감한 입력"))
    visible_text = caplog.text + str(raised.value)
    assert "EmbeddingServerError" in caplog.text
    assert "status=503" in caplog.text
    assert "action=send_embedding_request" in caplog.text
    for hidden in (
        SAMPLE_CREDENTIAL,
        RESPONSE_BODY_MARKER,
        "민감한 입력",
        SAMPLE_BASE_URL,
    ):
        assert hidden not in visible_text


@pytest.mark.parametrize(
    ("base_url", "token"), [("", SAMPLE_CREDENTIAL), (SAMPLE_BASE_URL, "")]
)
def test_constructor_rejects_missing_base_url_or_token(
    base_url: str, token: str
) -> None:
    with pytest.raises(InvalidInputError):
        HttpEmbeddingTransport(base_url, SecretStr(token), SAMPLE_DIMENSION)


@pytest.mark.parametrize(
    "embedding_json",
    ['["1", "2", "3"]', "[NaN, 1.0, 2.0]", "[Infinity, 1.0, 2.0]", "[true, 1, 2]"],
    ids=["string", "nan", "infinity", "boolean"],
)
def test_send_embedding_request_rejects_non_finite_or_non_numeric_vector(
    embedding_json: str,
) -> None:
    body = f'{{"data": [{{"index": 0, "embedding": {embedding_json}}}]}}'.encode()
    counter = CallCounter(lambda request: httpx.Response(HTTP_OK, content=body))
    with pytest.raises(EmbeddingResponseFormatError):
        build_transport(counter).send_embedding_request(build_request("a"))
    assert len(counter.requests) == 1


def test_send_embedding_request_rejects_duplicate_response_index() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        items = [{"index": 0, "embedding": build_vector(index)} for index in range(2)]
        return httpx.Response(HTTP_OK, json={"data": items})

    with pytest.raises(EmbeddingResponseFormatError):
        build_transport(CallCounter(respond)).send_embedding_request(
            build_request("a", "b")
        )


def test_send_embedding_request_sends_nothing_for_empty_input() -> None:
    counter = CallCounter(lambda request: build_success_response(0))
    reply = build_transport(counter).send_embedding_request(build_request())
    assert reply.vectors == []
    assert counter.requests == []


def test_send_embedding_request_discards_partial_vectors_when_later_batch_fails() -> (
    None
):
    responses = [
        build_success_response(MAX_TEXTS_PER_HTTP_REQUEST),
        httpx.Response(HTTP_UNAUTHORIZED),
    ]
    counter = CallCounter(lambda request: responses.pop(0))
    texts = tuple(str(number) for number in range(MAX_TEXTS_PER_HTTP_REQUEST + 1))
    with pytest.raises(EmbeddingAuthenticationError):
        build_transport(counter).send_embedding_request(build_request(*texts))
    assert len(counter.requests) == BATCHES_BEFORE_FAILURE


@pytest.mark.parametrize("retry_after", ["-5", "soon", "nan", "inf"])
def test_send_embedding_request_ignores_invalid_retry_after(retry_after: str) -> None:
    responses = [
        httpx.Response(HTTP_TOO_MANY_REQUESTS, headers={"Retry-After": retry_after}),
        build_success_response(1),
    ]
    sleeper = SleepRecorder()
    build_transport(
        CallCounter(lambda request: responses.pop(0)), sleeper
    ).send_embedding_request(build_request("a"))
    assert sleeper.delays == [1.0]


def test_send_embedding_request_honors_retry_after_http_date() -> None:
    retry_at = datetime.now(UTC) + timedelta(seconds=RETRY_AFTER_SECONDS + 3)
    responses = [
        httpx.Response(
            HTTP_TOO_MANY_REQUESTS,
            headers={"Retry-After": format_datetime(retry_at, usegmt=True)},
        ),
        build_success_response(1),
    ]
    sleeper = SleepRecorder()
    build_transport(
        CallCounter(lambda request: responses.pop(0)), sleeper
    ).send_embedding_request(build_request("a"))
    assert 0 < sleeper.delays[0] <= RETRY_AFTER_SECONDS + 3


def test_send_embedding_request_treats_past_retry_after_date_as_no_wait() -> None:
    responses = [
        httpx.Response(
            HTTP_TOO_MANY_REQUESTS,
            headers={"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"},
        ),
        build_success_response(1),
    ]
    sleeper = SleepRecorder()
    build_transport(
        CallCounter(lambda request: responses.pop(0)), sleeper
    ).send_embedding_request(build_request("a"))
    assert sleeper.delays == [0.0]


def respond_with_numeric_text_vectors(request: httpx.Request) -> httpx.Response:
    items = [
        {"index": index, "embedding": [float(text), 0.0, 1.0]}
        for index, text in enumerate(read_input_texts(request))
    ]
    return httpx.Response(HTTP_OK, json={"data": items})


def respond_with_one_vector_per_text(request: httpx.Request) -> httpx.Response:
    return build_success_response(len(read_input_texts(request)))


def read_estimated_tokens_per_request(counter: CallCounter) -> list[int]:
    return [
        sum(
            estimate_token_count_by_utf8_byte_length(text)
            for text in read_input_texts(sent)
        )
        for sent in counter.requests
    ]


def test_estimate_token_count_by_utf8_byte_length_counts_hangul_bytes() -> None:
    assert estimate_token_count_by_utf8_byte_length("") == 0
    assert estimate_token_count_by_utf8_byte_length("abc") == len("abc")
    assert (
        estimate_token_count_by_utf8_byte_length("가나다")
        == len("가나다") * HANGUL_SYLLABLE_BYTES
    )


def test_send_embedding_request_splits_by_estimated_token_total_in_order() -> None:
    counter = CallCounter(respond_with_numeric_text_vectors)
    texts = tuple(
        str(number).zfill(LARGE_TEXT_BYTES) for number in range(LARGE_TEXT_COUNT)
    )
    reply = build_transport(counter).send_embedding_request(build_request(*texts))
    assert [len(read_input_texts(sent)) for sent in counter.requests] == [2, 2, 1]
    assert all(
        estimated_tokens <= MAX_ESTIMATED_TOKENS_PER_HTTP_REQUEST
        for estimated_tokens in read_estimated_tokens_per_request(counter)
    )
    assert [vector[0] for vector in reply.vectors] == [
        float(number) for number in range(LARGE_TEXT_COUNT)
    ]


def test_send_embedding_request_sends_once_when_estimated_total_is_under_limit() -> (
    None
):
    counter = CallCounter(respond_with_one_vector_per_text)
    texts = ("a" * LARGE_TEXT_BYTES, "b" * LARGE_TEXT_BYTES)
    reply = build_transport(counter).send_embedding_request(build_request(*texts))
    assert len(counter.requests) == 1
    assert len(reply.vectors) == len(texts)


def test_send_embedding_request_sends_once_when_estimated_total_equals_limit() -> None:
    counter = CallCounter(respond_with_one_vector_per_text)
    texts = ("a" * HALF_LIMIT_BYTES, "b" * HALF_LIMIT_BYTES)
    build_transport(counter).send_embedding_request(build_request(*texts))
    assert read_estimated_tokens_per_request(counter) == [
        MAX_ESTIMATED_TOKENS_PER_HTTP_REQUEST
    ]


def test_send_embedding_request_splits_when_estimated_total_is_one_over_limit() -> None:
    counter = CallCounter(respond_with_one_vector_per_text)
    texts = ("a" * HALF_LIMIT_BYTES, "b" * (HALF_LIMIT_BYTES + 1))
    build_transport(counter).send_embedding_request(build_request(*texts))
    assert read_estimated_tokens_per_request(counter) == [
        HALF_LIMIT_BYTES,
        HALF_LIMIT_BYTES + 1,
    ]


def test_send_embedding_request_applies_text_count_and_token_limits_together() -> None:
    counter = CallCounter(respond_with_one_vector_per_text)
    large_text_bytes = MAX_ESTIMATED_TOKENS_PER_HTTP_REQUEST - 1000
    texts = ("a" * large_text_bytes, *("b" * SMALL_TEXT_BYTES,) * SMALL_TEXT_COUNT)
    reply = build_transport(counter).send_embedding_request(build_request(*texts))
    assert [len(read_input_texts(sent)) for sent in counter.requests] == [
        1001,
        MAX_TEXTS_PER_HTTP_REQUEST,
        SMALL_TEXT_COUNT - 1000 - MAX_TEXTS_PER_HTTP_REQUEST,
    ]
    assert read_estimated_tokens_per_request(counter)[0] == (
        MAX_ESTIMATED_TOKENS_PER_HTTP_REQUEST
    )
    assert len(reply.vectors) == len(texts)


def test_send_embedding_request_estimates_hangul_text_by_byte_length() -> None:
    counter = CallCounter(respond_with_one_vector_per_text)
    hangul_text = "가" * HANGUL_SYLLABLES_PER_TEXT
    assert len(hangul_text) * 2 < MAX_ESTIMATED_TOKENS_PER_HTTP_REQUEST
    build_transport(counter).send_embedding_request(
        build_request(hangul_text, hangul_text)
    )
    assert read_estimated_tokens_per_request(counter) == [
        HANGUL_SYLLABLES_PER_TEXT * HANGUL_SYLLABLE_BYTES,
        HANGUL_SYLLABLES_PER_TEXT * HANGUL_SYLLABLE_BYTES,
    ]


def test_split_texts_into_batches_uses_given_token_estimator() -> None:
    batches = split_texts_into_batches(
        ["a", "b", "c"],
        max_texts_per_batch=MAX_TEXTS_PER_HTTP_REQUEST,
        max_estimated_tokens_per_batch=MAX_ESTIMATED_TOKENS_PER_HTTP_REQUEST,
        estimate_token_count=lambda text: HALF_LIMIT_BYTES,
    )
    assert batches == [["a", "b"], ["c"]]


def test_split_texts_into_batches_keeps_oversized_text_alone_without_empty_batch() -> (
    None
):
    batches = split_texts_into_batches(
        ["a", "bbbbbb", "c", "d"],
        max_texts_per_batch=2,
        max_estimated_tokens_per_batch=3,
        estimate_token_count=estimate_token_count_by_utf8_byte_length,
    )
    assert batches == [["a"], ["bbbbbb"], ["c", "d"]]


def test_split_texts_into_batches_returns_no_batch_for_empty_input() -> None:
    batches = split_texts_into_batches(
        [],
        max_texts_per_batch=2,
        max_estimated_tokens_per_batch=3,
        estimate_token_count=estimate_token_count_by_utf8_byte_length,
    )
    assert batches == []
