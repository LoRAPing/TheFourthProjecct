from kant4.shared_model.types import ErrorCode


class ContractError(Exception):
    code: ErrorCode = ErrorCode.INTERNAL

    def __init__(self, message: str = "") -> None:
        super().__init__(message)
        self.message = message


class IndexNotReadyError(ContractError):
    code = ErrorCode.INDEX_NOT_READY


class RetrievalError(ContractError):
    code = ErrorCode.RETRIEVAL_FAILED


class IngestError(ContractError):
    code = ErrorCode.INGEST_FAILED


class InvalidInputError(ContractError):
    code = ErrorCode.INVALID_INPUT


class ModelCallError(ContractError):
    code = ErrorCode.MODEL_FAILED


class ModelTimeoutError(ModelCallError):
    code = ErrorCode.MODEL_TIMEOUT


class OutputInvalidError(ContractError):
    code = ErrorCode.OUTPUT_INVALID
