import math
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from http import HTTPStatus

import httpx

from kant4.model_client.transports.errors import (
    EmbeddingAuthenticationError,
    EmbeddingConnectionError,
    EmbeddingRateLimitError,
    EmbeddingRequestRejectedError,
    EmbeddingRequestTimeoutError,
    EmbeddingServerError,
)
from kant4.shared_model.errors import ContractError

AUTHENTICATION_STATUS_CODES = frozenset({HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN})
FIRST_SERVER_ERROR_STATUS = 500


class EmbeddingAttemptFailedError(Exception):
    def __init__(
        self,
        error: ContractError,
        status_code: int | None,
        retryable: bool,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(type(error).__name__)
        self.error = error
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after_seconds = retry_after_seconds


def parse_retry_after_date_seconds(header_value: str) -> float | None:
    try:
        retry_at = parsedate_to_datetime(header_value)
    except (TypeError, ValueError):
        return None
    if retry_at.tzinfo is None:
        return None
    return max(0.0, (retry_at - datetime.now(UTC)).total_seconds())


def parse_retry_after_seconds(header_value: str | None) -> float | None:
    if header_value is None:
        return None
    try:
        seconds = float(header_value)
    except ValueError:
        return parse_retry_after_date_seconds(header_value)
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return seconds


def build_status_failure(
    status_code: int, retry_after_header: str | None
) -> EmbeddingAttemptFailedError:
    if status_code in AUTHENTICATION_STATUS_CODES:
        return EmbeddingAttemptFailedError(
            EmbeddingAuthenticationError(
                f"임베딩 서버가 인증을 거부했다 (상태 {status_code}). "
                "EMBEDDING_API_TOKEN 설정을 확인한다"
            ),
            status_code,
            retryable=False,
        )
    if status_code == HTTPStatus.TOO_MANY_REQUESTS:
        return EmbeddingAttemptFailedError(
            EmbeddingRateLimitError(
                "임베딩 서버 요청 한도를 넘었다 (상태 429). 잠시 뒤 다시 시도한다"
            ),
            status_code,
            retryable=True,
            retry_after_seconds=parse_retry_after_seconds(retry_after_header),
        )
    if status_code >= FIRST_SERVER_ERROR_STATUS:
        return EmbeddingAttemptFailedError(
            EmbeddingServerError(
                f"임베딩 서버가 오류로 응답했다 (상태 {status_code}). "
                "서버 상태를 확인한다"
            ),
            status_code,
            retryable=True,
        )
    return EmbeddingAttemptFailedError(
        EmbeddingRequestRejectedError(
            f"임베딩 서버가 요청을 받아들이지 않았다 (상태 {status_code}). "
            "EMBEDDING_BASE_URL · EMBEDDING_MODEL_NAME 설정을 확인한다"
        ),
        status_code,
        retryable=False,
    )


def build_transport_failure(error: httpx.TransportError) -> EmbeddingAttemptFailedError:
    if isinstance(error, httpx.TimeoutException):
        return EmbeddingAttemptFailedError(
            EmbeddingRequestTimeoutError(
                "임베딩 호출 시간이 초과되었다. 타임아웃 설정과 서버 상태를 확인한다"
            ),
            None,
            retryable=True,
        )
    return EmbeddingAttemptFailedError(
        EmbeddingConnectionError(
            "임베딩 서버에 연결하지 못했다. EMBEDDING_BASE_URL 과 네트워크를 확인한다"
        ),
        None,
        retryable=True,
    )
