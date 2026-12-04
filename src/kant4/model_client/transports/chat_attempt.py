from http import HTTPStatus

import httpx

from kant4.model_client.transports.errors import (
    ChatAuthenticationError,
    ChatConnectionError,
    ChatRateLimitError,
    ChatRequestRejectedError,
    ChatRequestTimeoutError,
    ChatServerBusyError,
    ChatServerError,
)
from kant4.model_client.transports.http_attempt import (
    AUTHENTICATION_STATUS_CODES,
    FIRST_SERVER_ERROR_STATUS,
    HttpAttemptFailedError,
    parse_retry_after_seconds,
)

LIMIT_REJECTED_STATUS_CODES = frozenset(
    {
        HTTPStatus.BAD_REQUEST,
        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
        HTTPStatus.UNPROCESSABLE_ENTITY,
    }
)
BUSY_STATUS_CODES = frozenset(
    {HTTPStatus.TOO_MANY_REQUESTS, HTTPStatus.SERVICE_UNAVAILABLE}
)


def build_authentication_failure(status_code: int) -> HttpAttemptFailedError:
    return HttpAttemptFailedError(
        ChatAuthenticationError(
            f"생성 모델 서버가 인증을 거부했다 (상태 {status_code}). "
            "GENERATION_*_API_TOKEN · JUDGE_API_TOKEN 설정을 확인한다"
        ),
        status_code,
        retryable=False,
    )


def build_limit_rejected_failure(status_code: int) -> HttpAttemptFailedError:
    return HttpAttemptFailedError(
        ChatRequestRejectedError(
            f"생성 모델 서버가 요청을 거부했다 (상태 {status_code}). "
            "입력과 출력 합계 한도를 확인한다"
        ),
        status_code,
        retryable=False,
    )


def build_model_not_ready_failure(status_code: int) -> HttpAttemptFailedError:
    return HttpAttemptFailedError(
        ChatRequestRejectedError(
            f"생성 모델 서버가 요청을 거부했다 (상태 {status_code}). "
            "요청한 모델이 아직 준비되지 않았다"
        ),
        status_code,
        retryable=False,
    )


def build_busy_failure(
    status_code: int, retry_after_header: str | None
) -> HttpAttemptFailedError:
    error: ChatRateLimitError | ChatServerBusyError
    if status_code == HTTPStatus.TOO_MANY_REQUESTS:
        error = ChatRateLimitError(
            "생성 모델 서버 요청 한도를 넘었다 (상태 429). 잠시 뒤 다시 시도한다"
        )
    else:
        error = ChatServerBusyError(
            f"생성 모델 서버가 준비 중이거나 사용 중이다 (상태 {status_code}). "
            "유휴 Endpoint 는 깨어나는 데 몇 분이 걸릴 수 있다"
        )
    return HttpAttemptFailedError(
        error,
        status_code,
        retryable=True,
        retry_after_seconds=parse_retry_after_seconds(retry_after_header),
    )


def build_other_status_failure(status_code: int) -> HttpAttemptFailedError:
    if status_code >= FIRST_SERVER_ERROR_STATUS:
        return HttpAttemptFailedError(
            ChatServerError(
                f"생성 모델 서버가 오류로 응답했다 (상태 {status_code}). "
                "서버 상태를 확인한다"
            ),
            status_code,
            retryable=True,
        )
    return HttpAttemptFailedError(
        ChatRequestRejectedError(
            f"생성 모델 서버가 요청을 받아들이지 않았다 (상태 {status_code}). "
            "*_BASE_URL · *_MODEL_NAME 설정을 확인한다"
        ),
        status_code,
        retryable=False,
    )


def build_status_failure(
    status_code: int, retry_after_header: str | None
) -> HttpAttemptFailedError:
    if status_code in AUTHENTICATION_STATUS_CODES:
        return build_authentication_failure(status_code)
    if status_code in BUSY_STATUS_CODES:
        return build_busy_failure(status_code, retry_after_header)
    if status_code in LIMIT_REJECTED_STATUS_CODES:
        return build_limit_rejected_failure(status_code)
    if status_code == HTTPStatus.CONFLICT:
        return build_model_not_ready_failure(status_code)
    return build_other_status_failure(status_code)


def build_transport_failure(error: httpx.TransportError) -> HttpAttemptFailedError:
    if isinstance(error, httpx.TimeoutException):
        return HttpAttemptFailedError(
            ChatRequestTimeoutError(
                "생성 호출 시간이 초과되었다. 타임아웃 설정과 서버 상태를 확인한다"
            ),
            None,
            retryable=True,
        )
    return HttpAttemptFailedError(
        ChatConnectionError(
            "생성 모델 서버에 연결하지 못했다. *_BASE_URL 과 네트워크를 확인한다"
        ),
        None,
        retryable=True,
    )
