import pytest

from kant4.app.api.error_status import (
    ERROR_HTTP_STATUS,
    HTTP_INTERNAL_SERVER_ERROR,
    HTTP_OK,
    LISTED_ERROR_HTTP_STATUSES,
    find_response_status_code,
)
from kant4.shared_model.types import AnswerStatus, ErrorCode
from tests.app.builders import build_stub_response

EXPECTED_ERROR_HTTP_STATUS = {
    ErrorCode.INVALID_INPUT: 400,
    ErrorCode.INDEX_NOT_READY: 503,
    ErrorCode.RETRIEVAL_FAILED: 502,
    ErrorCode.MODEL_TIMEOUT: 504,
    ErrorCode.MODEL_FAILED: 502,
    ErrorCode.OUTPUT_INVALID: 502,
    ErrorCode.INTERNAL: 500,
}
CODES_OUTSIDE_THE_TABLE = [ErrorCode.INGEST_FAILED, ErrorCode.SESSION_NOT_FOUND]


def test_error_http_status_table_matches_the_contract() -> None:
    assert ERROR_HTTP_STATUS == EXPECTED_ERROR_HTTP_STATUS


def test_listed_error_http_statuses_are_the_distinct_table_values_in_order() -> None:
    assert LISTED_ERROR_HTTP_STATUSES == (400, 500, 502, 503, 504)


@pytest.mark.parametrize(
    "status",
    [
        AnswerStatus.ANSWERED,
        AnswerStatus.NEEDS_CLARIFICATION,
        AnswerStatus.ABSTAINED,
    ],
)
def test_find_response_status_code_is_ok_for_every_handled_status(
    status: AnswerStatus,
) -> None:
    assert find_response_status_code(build_stub_response(status)) == HTTP_OK


@pytest.mark.parametrize(
    ("error_code", "expected_status"), EXPECTED_ERROR_HTTP_STATUS.items()
)
def test_find_response_status_code_follows_the_table_for_error_status(
    error_code: ErrorCode, expected_status: int
) -> None:
    response = build_stub_response(AnswerStatus.ERROR, error_code)
    assert find_response_status_code(response) == expected_status


@pytest.mark.parametrize("error_code", CODES_OUTSIDE_THE_TABLE)
def test_find_response_status_code_falls_back_to_500_for_codes_outside_the_table(
    error_code: ErrorCode,
) -> None:
    response = build_stub_response(AnswerStatus.ERROR, error_code)
    assert find_response_status_code(response) == HTTP_INTERNAL_SERVER_ERROR


def test_every_error_code_is_either_in_the_table_or_known_to_be_outside_it() -> None:
    assert set(ErrorCode) == set(ERROR_HTTP_STATUS) | set(CODES_OUTSIDE_THE_TABLE)
