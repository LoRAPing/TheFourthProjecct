import math

from kant4.shared_model.errors import ModelCallError


def check_vector_shapes(
    vectors: list[list[float]], expected_count: int, dimension: int
) -> None:
    if len(vectors) != expected_count:
        raise ModelCallError(
            f"임베딩 응답 개수가 요청과 다르다 ({len(vectors)} != {expected_count})"
        )
    for index, vector in enumerate(vectors):
        if len(vector) != dimension:
            raise ModelCallError(
                f"임베딩 응답 {index}번의 차원이 설정과 다르다 "
                f"({len(vector)} != {dimension})"
            )


def normalize_vector(vector: list[float]) -> list[float]:
    length = math.sqrt(math.fsum(value * value for value in vector))
    if length == 0.0:
        raise ModelCallError("임베딩 응답에 길이가 0인 벡터가 있다")
    return [value / length for value in vector]
