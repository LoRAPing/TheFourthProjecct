import math

import pytest

from kant4.model_client.transports import (
    EmbeddingRequest,
    EmbeddingTransport,
    FakeEmbeddingTransport,
)
from kant4.model_client.transports.fake_embedding import build_hashed_vector
from kant4.shared_model.errors import InvalidInputError
from tests.model_client.conformance import calculate_vector_length

DIMENSION = 32
TIMEOUT_SECONDS = 5.0
LENGTH_TOLERANCE = 1e-9


def build_embedding_request(*texts: str) -> EmbeddingRequest:
    return EmbeddingRequest(
        model_name="fake-model", texts=texts, timeout_seconds=TIMEOUT_SECONDS
    )


def calculate_dot_product(left: list[float], right: list[float]) -> float:
    return math.fsum(
        left_value * right_value
        for left_value, right_value in zip(left, right, strict=True)
    )


def test_fake_embedding_transport_satisfies_embedding_transport_protocol() -> None:
    assert isinstance(FakeEmbeddingTransport(DIMENSION), EmbeddingTransport)


def test_fake_embedding_transport_returns_one_vector_per_text_in_order() -> None:
    transport = FakeEmbeddingTransport(DIMENSION)
    reply = transport.send_embedding_request(build_embedding_request("가 나", "다 라"))
    assert len(reply.vectors) == len(("가 나", "다 라"))
    assert reply.vectors[0] == build_hashed_vector("가 나", DIMENSION)
    assert reply.vectors[1] == build_hashed_vector("다 라", DIMENSION)


def test_fake_embedding_transport_returns_no_vectors_for_no_texts() -> None:
    transport = FakeEmbeddingTransport(DIMENSION)
    assert transport.send_embedding_request(build_embedding_request()).vectors == []


def test_fake_embedding_transport_returns_same_vector_for_same_text() -> None:
    transport = FakeEmbeddingTransport(DIMENSION)
    first_reply = transport.send_embedding_request(build_embedding_request("배송 지연"))
    second_reply = transport.send_embedding_request(
        build_embedding_request("배송 지연")
    )
    assert first_reply == second_reply


def test_fake_embedding_transport_returns_vectors_of_configured_dimension() -> None:
    transport = FakeEmbeddingTransport(DIMENSION)
    reply = transport.send_embedding_request(build_embedding_request("배송 지연"))
    assert len(reply.vectors[0]) == DIMENSION


def test_fake_embedding_transport_records_received_requests() -> None:
    transport = FakeEmbeddingTransport(DIMENSION)
    request = build_embedding_request("배송")
    transport.send_embedding_request(request)
    assert transport.received_requests == [request]


def test_fake_embedding_transport_rejects_dimension_below_one() -> None:
    with pytest.raises(InvalidInputError):
        FakeEmbeddingTransport(0)


@pytest.mark.parametrize("text", ["배송 지연 보상", "", "   ", "단어"])
def test_build_hashed_vector_returns_unit_length_vector(text: str) -> None:
    vector = build_hashed_vector(text, DIMENSION)
    assert len(vector) == DIMENSION
    assert abs(calculate_vector_length(vector) - 1.0) < LENGTH_TOLERANCE


def test_build_hashed_vector_ignores_case_and_extra_whitespace() -> None:
    assert build_hashed_vector("Delay  Claim", DIMENSION) == build_hashed_vector(
        "delay claim", DIMENSION
    )


def test_build_hashed_vector_is_closer_for_texts_sharing_words() -> None:
    query = build_hashed_vector("배송 지연 보상", DIMENSION)
    related = build_hashed_vector("배송 지연 보상 규정", DIMENSION)
    unrelated = build_hashed_vector("선적 서류 제출 기한", DIMENSION)
    assert calculate_dot_product(query, related) > calculate_dot_product(
        query, unrelated
    )
