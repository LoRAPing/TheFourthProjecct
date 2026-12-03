import time
from collections.abc import Callable, Sequence

import httpx
from pydantic import SecretStr

from kant4.model_client.transports.embedding_attempt import (
    EmbeddingAttemptFailedError,
    build_status_failure,
    build_transport_failure,
)
from kant4.model_client.transports.embedding_response import parse_embedding_vectors
from kant4.model_client.transports.errors import log_embedding_failure
from kant4.model_client.transports.types import EmbeddingReply, EmbeddingRequest
from kant4.shared_model.errors import InvalidInputError

SEND_ACTION = "send_embedding_request"
MAX_TEXTS_PER_HTTP_REQUEST = 2048
MAX_ESTIMATED_TOKENS_PER_HTTP_REQUEST = 250_000
MAX_ATTEMPTS = 3
RETRY_BASE_DELAY_SECONDS = 1.0
RETRY_DELAY_FACTOR = 2.0
MAX_RETRY_DELAY_SECONDS = 20.0
ENCODING_FORMAT = "float"


def build_embeddings_url(base_url: str) -> str:
    return f"{base_url.rstrip('/')}/embeddings"


def estimate_token_count_by_utf8_byte_length(text: str) -> int:
    return len(text.encode("utf-8"))


def split_texts_into_batches(
    texts: Sequence[str],
    max_texts_per_batch: int,
    max_estimated_tokens_per_batch: int,
    estimate_token_count: Callable[[str], int],
) -> list[list[str]]:
    batches: list[list[str]] = []
    current_batch_texts: list[str] = []
    current_batch_estimated_tokens = 0
    for text in texts:
        text_estimated_tokens = estimate_token_count(text)
        exceeds_text_limit = len(current_batch_texts) >= max_texts_per_batch
        exceeds_token_limit = (
            current_batch_estimated_tokens + text_estimated_tokens
            > max_estimated_tokens_per_batch
        )
        if current_batch_texts and (exceeds_text_limit or exceeds_token_limit):
            batches.append(current_batch_texts)
            current_batch_texts = []
            current_batch_estimated_tokens = 0
        current_batch_texts.append(text)
        current_batch_estimated_tokens += text_estimated_tokens
    if current_batch_texts:
        batches.append(current_batch_texts)
    return batches


def calculate_retry_delay_seconds(
    attempt: int, retry_after_seconds: float | None
) -> float:
    if retry_after_seconds is not None:
        return min(retry_after_seconds, MAX_RETRY_DELAY_SECONDS)
    backoff_seconds = RETRY_BASE_DELAY_SECONDS * RETRY_DELAY_FACTOR ** (attempt - 1)
    return min(backoff_seconds, MAX_RETRY_DELAY_SECONDS)


class HttpEmbeddingTransport:
    def __init__(
        self,
        base_url: str,
        api_token: SecretStr,
        dimension: int,
        http_client: httpx.Client | None = None,
        sleep_seconds: Callable[[float], None] = time.sleep,
    ) -> None:
        if not base_url.strip():
            raise InvalidInputError("EMBEDDING_BASE_URL 값이 필요하다")
        if not api_token.get_secret_value():
            raise InvalidInputError("EMBEDDING_API_TOKEN 값이 필요하다")
        if dimension < 1:
            raise InvalidInputError("임베딩 차원은 1 이상이어야 한다")
        self._embeddings_url = build_embeddings_url(base_url.strip())
        self._api_token = api_token
        self._dimension = dimension
        self._http_client = httpx.Client() if http_client is None else http_client
        self._sleep_seconds = sleep_seconds

    def close(self) -> None:
        self._http_client.close()

    def send_embedding_request(self, request: EmbeddingRequest) -> EmbeddingReply:
        vectors: list[list[float]] = []
        for batch_texts in split_texts_into_batches(
            request.texts,
            MAX_TEXTS_PER_HTTP_REQUEST,
            MAX_ESTIMATED_TOKENS_PER_HTTP_REQUEST,
            estimate_token_count_by_utf8_byte_length,
        ):
            vectors.extend(self._send_batch_with_retry(request, batch_texts))
        return EmbeddingReply(vectors=vectors)

    def _send_batch_with_retry(
        self, request: EmbeddingRequest, batch_texts: Sequence[str]
    ) -> list[list[float]]:
        attempt = 0
        while True:
            attempt += 1
            try:
                return self._send_batch_once(request, batch_texts)
            except EmbeddingAttemptFailedError as failed:
                log_embedding_failure(
                    SEND_ACTION, failed.error, failed.status_code, attempt
                )
                if not failed.retryable or attempt >= MAX_ATTEMPTS:
                    raise failed.error from failed.__cause__
                self._sleep_seconds(
                    calculate_retry_delay_seconds(attempt, failed.retry_after_seconds)
                )

    def _send_batch_once(
        self, request: EmbeddingRequest, batch_texts: Sequence[str]
    ) -> list[list[float]]:
        try:
            response = self._http_client.post(
                self._embeddings_url,
                headers={
                    "Authorization": f"Bearer {self._api_token.get_secret_value()}"
                },
                json={
                    "model": request.model_name,
                    "input": list(batch_texts),
                    "encoding_format": ENCODING_FORMAT,
                },
                timeout=request.timeout_seconds,
            )
        except httpx.TransportError as error:
            raise build_transport_failure(error) from error
        if not response.is_success:
            raise build_status_failure(
                response.status_code, response.headers.get("Retry-After")
            )
        return parse_embedding_vectors(
            response.content, len(batch_texts), self._dimension, response.status_code
        )
