import pytest

from kant4.shared_model.errors import (
    ContractError,
    IndexNotReadyError,
    IngestError,
    InvalidInputError,
    ModelCallError,
    ModelTimeoutError,
    OutputInvalidError,
    RetrievalError,
)
from kant4.shared_model.types import ErrorCode

ERROR_CODE_BY_ERROR_CLASS: dict[type[ContractError], ErrorCode] = {
    ContractError: ErrorCode.INTERNAL,
    IndexNotReadyError: ErrorCode.INDEX_NOT_READY,
    RetrievalError: ErrorCode.RETRIEVAL_FAILED,
    IngestError: ErrorCode.INGEST_FAILED,
    InvalidInputError: ErrorCode.INVALID_INPUT,
    ModelCallError: ErrorCode.MODEL_FAILED,
    ModelTimeoutError: ErrorCode.MODEL_TIMEOUT,
    OutputInvalidError: ErrorCode.OUTPUT_INVALID,
}


@pytest.mark.parametrize(
    ("error_class", "expected_code"), list(ERROR_CODE_BY_ERROR_CLASS.items())
)
def test_error_class_carries_matching_error_code(
    error_class: type[ContractError], expected_code: ErrorCode
) -> None:
    assert error_class("메시지").code is expected_code


def test_every_error_code_except_session_not_found_has_an_error_class() -> None:
    covered_codes = set(ERROR_CODE_BY_ERROR_CLASS.values())
    assert covered_codes == set(ErrorCode) - {ErrorCode.SESSION_NOT_FOUND}


@pytest.mark.parametrize("error_class", list(ERROR_CODE_BY_ERROR_CLASS))
def test_error_class_derives_from_contract_error(
    error_class: type[ContractError],
) -> None:
    assert issubclass(error_class, ContractError)
    assert issubclass(error_class, Exception)


def test_model_timeout_error_derives_from_model_call_error() -> None:
    assert issubclass(ModelTimeoutError, ModelCallError)


def test_error_keeps_message() -> None:
    error = RetrievalError("검색 실패")
    assert error.message == "검색 실패"
    assert str(error) == "검색 실패"


def test_error_defaults_message_to_empty() -> None:
    assert ContractError().message == ""


def test_contract_error_catches_subclass() -> None:
    with pytest.raises(ContractError) as raised:
        raise ModelTimeoutError("시간 초과")
    assert raised.value.code is ErrorCode.MODEL_TIMEOUT
