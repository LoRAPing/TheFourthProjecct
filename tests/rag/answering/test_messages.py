import pytest

from kant4.rag.answering.messages import (
    ERROR_ANSWERS,
    ERROR_REASONS,
    find_error_answer,
    find_error_reason,
)
from kant4.shared_model.types import ErrorCode

CODES_WITH_OWN_MESSAGE = [
    ErrorCode.INVALID_INPUT,
    ErrorCode.INDEX_NOT_READY,
    ErrorCode.RETRIEVAL_FAILED,
    ErrorCode.MODEL_TIMEOUT,
    ErrorCode.MODEL_FAILED,
    ErrorCode.OUTPUT_INVALID,
    ErrorCode.INTERNAL,
]


@pytest.mark.parametrize("error_code", CODES_WITH_OWN_MESSAGE)
def test_find_error_answer_and_reason_return_fixed_text_per_code(
    error_code: ErrorCode,
) -> None:
    assert find_error_answer(error_code) == ERROR_ANSWERS[error_code]
    assert find_error_reason(error_code) == ERROR_REASONS[error_code]
    assert find_error_answer(error_code)
    assert find_error_reason(error_code)


@pytest.mark.parametrize(
    "error_code", [ErrorCode.INGEST_FAILED, ErrorCode.SESSION_NOT_FOUND]
)
def test_find_error_answer_and_reason_fall_back_to_internal_text(
    error_code: ErrorCode,
) -> None:
    assert find_error_answer(error_code) == ERROR_ANSWERS[ErrorCode.INTERNAL]
    assert find_error_reason(error_code) == ERROR_REASONS[ErrorCode.INTERNAL]
