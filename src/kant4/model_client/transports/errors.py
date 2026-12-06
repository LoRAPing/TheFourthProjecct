import logging

from kant4.shared_model.errors import (
    ContractError,
    ModelCallError,
    ModelTimeoutError,
    OutputInvalidError,
)

NO_STATUS = "-"

logger = logging.getLogger(__name__)


class EmbeddingHttpCallError(ModelCallError):
    pass


class EmbeddingAuthenticationError(EmbeddingHttpCallError):
    pass


class EmbeddingRateLimitError(EmbeddingHttpCallError):
    pass


class EmbeddingServerError(EmbeddingHttpCallError):
    pass


class EmbeddingRequestRejectedError(EmbeddingHttpCallError):
    pass


class EmbeddingConnectionError(EmbeddingHttpCallError):
    pass


class EmbeddingResponseFormatError(EmbeddingHttpCallError):
    pass


class EmbeddingDimensionMismatchError(EmbeddingHttpCallError):
    pass


class EmbeddingRequestTimeoutError(ModelTimeoutError):
    pass


class RerankLocalDependencyMissingError(ModelCallError):
    pass


class RerankLocalModelLoadError(ModelCallError):
    pass


class ChatHttpCallError(ModelCallError):
    pass


class ChatAuthenticationError(ChatHttpCallError):
    pass


class ChatRateLimitError(ChatHttpCallError):
    pass


class ChatServerBusyError(ChatHttpCallError):
    pass


class ChatServerError(ChatHttpCallError):
    pass


class ChatRequestRejectedError(ChatHttpCallError):
    pass


class ChatConnectionError(ChatHttpCallError):
    pass


class ChatResponseFormatError(ChatHttpCallError):
    pass


class ChatRequestTimeoutError(ModelTimeoutError):
    pass


class DecisionHttpCallError(ModelCallError):
    pass


class DecisionAuthenticationError(DecisionHttpCallError):
    pass


class DecisionRateLimitError(DecisionHttpCallError):
    pass


class DecisionServerError(DecisionHttpCallError):
    pass


class DecisionRequestRejectedError(DecisionHttpCallError):
    pass


class DecisionConnectionError(DecisionHttpCallError):
    pass


class DecisionResponseFormatError(OutputInvalidError):
    pass


class DecisionRequestTimeoutError(ModelTimeoutError):
    pass


def log_chat_failure(
    action: str, error: ContractError, status_code: int | None, attempt: int
) -> None:
    logger.warning(
        "생성 호출 실패 action=%s error=%s status=%s attempt=%d",
        action,
        type(error).__name__,
        NO_STATUS if status_code is None else status_code,
        attempt,
    )


def log_decision_failure(
    action: str, error: ContractError, status_code: int | None, attempt: int
) -> None:
    logger.warning(
        "결정 호출 실패 action=%s error=%s status=%s attempt=%d",
        action,
        type(error).__name__,
        NO_STATUS if status_code is None else status_code,
        attempt,
    )


def log_embedding_failure(
    action: str, error: ContractError, status_code: int | None, attempt: int
) -> None:
    logger.warning(
        "임베딩 호출 실패 action=%s error=%s status=%s attempt=%d",
        action,
        type(error).__name__,
        NO_STATUS if status_code is None else status_code,
        attempt,
    )


def log_rerank_local_failure(action: str, error: ContractError) -> None:
    logger.warning(
        "재순위 로컬 호출 실패 action=%s error=%s", action, type(error).__name__
    )
