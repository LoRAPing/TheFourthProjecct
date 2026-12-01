from kant4.shared_model.types import AnswerStatus, ErrorCode, QueryResponse

HTTP_OK = 200
HTTP_SESSION_NOT_FOUND = 404
HTTP_INTERNAL_SERVER_ERROR = 500
HTTP_SESSION_READ_FAILED = 503

ERROR_HTTP_STATUS: dict[ErrorCode, int] = {
    ErrorCode.INVALID_INPUT: 400,
    ErrorCode.INDEX_NOT_READY: 503,
    ErrorCode.RETRIEVAL_FAILED: 502,
    ErrorCode.MODEL_TIMEOUT: 504,
    ErrorCode.MODEL_FAILED: 502,
    ErrorCode.OUTPUT_INVALID: 502,
    ErrorCode.INTERNAL: HTTP_INTERNAL_SERVER_ERROR,
}

LISTED_ERROR_HTTP_STATUSES: tuple[int, ...] = tuple(
    sorted(set(ERROR_HTTP_STATUS.values()))
)


def find_response_status_code(response: QueryResponse) -> int:
    if response.status is not AnswerStatus.ERROR:
        return HTTP_OK
    error_code = response.error_code or ErrorCode.INTERNAL
    return ERROR_HTTP_STATUS.get(error_code, HTTP_INTERNAL_SERVER_ERROR)
