import math
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from http import HTTPStatus

from kant4.shared_model.errors import ContractError

AUTHENTICATION_STATUS_CODES = frozenset({HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN})
FIRST_SERVER_ERROR_STATUS = 500
MAX_ATTEMPTS = 3
RETRY_BASE_DELAY_SECONDS = 1.0
RETRY_DELAY_FACTOR = 2.0
MAX_RETRY_DELAY_SECONDS = 20.0


class HttpAttemptFailedError(Exception):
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


def calculate_retry_delay_seconds(
    attempt: int, retry_after_seconds: float | None
) -> float:
    if retry_after_seconds is not None:
        return min(retry_after_seconds, MAX_RETRY_DELAY_SECONDS)
    backoff_seconds = RETRY_BASE_DELAY_SECONDS * RETRY_DELAY_FACTOR ** (attempt - 1)
    return min(backoff_seconds, MAX_RETRY_DELAY_SECONDS)
