from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from kant4.model_client.transports.embedding_attempt import EmbeddingAttemptFailedError
from kant4.model_client.transports.errors import (
    EmbeddingDimensionMismatchError,
    EmbeddingResponseFormatError,
)

FiniteNumber = Annotated[float, Field(strict=True, allow_inf_nan=False)]


class EmbeddingItemPayload(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    index: Annotated[int, Field(strict=True)]
    embedding: list[FiniteNumber]


class EmbeddingResponsePayload(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    data: list[EmbeddingItemPayload]


def build_format_failure(status_code: int, reason: str) -> EmbeddingAttemptFailedError:
    return EmbeddingAttemptFailedError(
        EmbeddingResponseFormatError(
            f"임베딩 응답 형식이 맞지 않는다 ({reason}). 서버가 OpenAI 호환 "
            "/embeddings 응답을 주는지 확인한다"
        ),
        status_code,
        retryable=False,
    )


def read_embedding_payload(
    content: bytes, status_code: int
) -> EmbeddingResponsePayload:
    try:
        return EmbeddingResponsePayload.model_validate_json(content)
    except ValidationError as error:
        raise build_format_failure(status_code, "JSON 또는 필수 필드") from error


def sort_vectors_by_index(
    payload: EmbeddingResponsePayload, expected_count: int, status_code: int
) -> list[list[float]]:
    if len(payload.data) != expected_count:
        raise build_format_failure(
            status_code, f"벡터 개수 {len(payload.data)} != 입력 개수 {expected_count}"
        )
    embeddings_by_index = {item.index: item.embedding for item in payload.data}
    if sorted(embeddings_by_index) != list(range(expected_count)):
        raise build_format_failure(status_code, "index 값이 0부터 이어지지 않는다")
    return [embeddings_by_index[index] for index in range(expected_count)]


def check_vector_dimensions(
    vectors: list[list[float]], dimension: int, status_code: int
) -> None:
    for index, vector in enumerate(vectors):
        if len(vector) != dimension:
            raise EmbeddingAttemptFailedError(
                EmbeddingDimensionMismatchError(
                    f"임베딩 응답 {index}번의 차원이 설정과 다르다 "
                    f"({len(vector)} != {dimension}). EMBEDDING_DIMENSION 을 확인한다"
                ),
                status_code,
                retryable=False,
            )


def parse_embedding_vectors(
    content: bytes, expected_count: int, dimension: int, status_code: int
) -> list[list[float]]:
    payload = read_embedding_payload(content, status_code)
    vectors = sort_vectors_by_index(payload, expected_count, status_code)
    check_vector_dimensions(vectors, dimension, status_code)
    return vectors
