from http import HTTPStatus

import httpx

from kant4.model_client.transports.errors import (
    DecisionAuthenticationError,
    DecisionConnectionError,
    DecisionRateLimitError,
    DecisionRequestRejectedError,
    DecisionRequestTimeoutError,
    DecisionServerError,
)
from kant4.model_client.transports.http_attempt import (
    AUTHENTICATION_STATUS_CODES,
    FIRST_SERVER_ERROR_STATUS,
    HttpAttemptFailedError,
    parse_retry_after_seconds,
)


def build_decision_authentication_failure(status_code: int) -> HttpAttemptFailedError:
    return HttpAttemptFailedError(
        DecisionAuthenticationError(
            f"결정 모델 서버가 인증을 거부했다 (상태 {status_code}). "
            "DECISION_API_TOKEN 설정을 확인한다"
        ),
        status_code,
        retryable=False,
    )


def build_decision_rate_limit_failure(
    status_code: int, retry_after_header: str | None
) -> HttpAttemptFailedError:
    return HttpAttemptFailedError(
        DecisionRateLimitError(
            "결정 모델 서버 요청 한도를 넘었다 (상태 429). 잠시 뒤 다시 시도한다"
        ),
        status_code,
        retryable=True,
        retry_after_seconds=parse_retry_after_seconds(retry_after_header),
    )


def build_decision_server_failure(
    status_code: int, retry_after_header: str | None
) -> HttpAttemptFailedError:
    return HttpAttemptFailedError(
        DecisionServerError(
            f"결정 모델 서버가 오류로 응답했다 (상태 {status_code}). "
            "서버 상태를 확인한다"
        ),
        status_code,
        retryable=True,
        retry_after_seconds=parse_retry_after_seconds(retry_after_header),
    )


def build_decision_rejected_failure(status_code: int) -> HttpAttemptFailedError:
    return HttpAttemptFailedError(
        DecisionRequestRejectedError(
            f"결정 모델 서버가 요청을 받아들이지 않았다 (상태 {status_code}). "
            "DECISION_BASE_URL · DECISION_MODEL_NAME 설정과 계정 한도를 확인한다"
        ),
        status_code,
        retryable=False,
    )


def build_decision_status_failure(
    status_code: int, retry_after_header: str | None
) -> HttpAttemptFailedError:
    if status_code in AUTHENTICATION_STATUS_CODES:
        return build_decision_authentication_failure(status_code)
    if status_code == HTTPStatus.TOO_MANY_REQUESTS:
        return build_decision_rate_limit_failure(status_code, retry_after_header)
    if status_code >= FIRST_SERVER_ERROR_STATUS:
        return build_decision_server_failure(status_code, retry_after_header)
    return build_decision_rejected_failure(status_code)


def build_decision_transport_failure(
    error: httpx.TransportError,
) -> HttpAttemptFailedError:
    if isinstance(error, httpx.TimeoutException):
        return HttpAttemptFailedError(
            DecisionRequestTimeoutError(
                "결정 호출 시간이 초과되었다. 타임아웃 설정과 서버 상태를 확인한다"
            ),
            None,
            retryable=True,
        )
    return HttpAttemptFailedError(
        DecisionConnectionError(
            "결정 모델 서버에 연결하지 못했다. DECISION_BASE_URL 과 네트워크를 확인한다"
        ),
        None,
        retryable=True,
    )
