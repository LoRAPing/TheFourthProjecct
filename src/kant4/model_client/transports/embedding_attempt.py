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
from kant4.model_client.transports.http_attempt import (
    AUTHENTICATION_STATUS_CODES,
    FIRST_SERVER_ERROR_STATUS,
    HttpAttemptFailedError,
    parse_retry_after_seconds,
)


class EmbeddingAttemptFailedError(HttpAttemptFailedError):
    pass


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
