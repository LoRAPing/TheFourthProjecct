import pytest

from kant4.model_client.transports import (
    FakeRerankTransport,
    RerankRequest,
    RerankTransport,
)
from kant4.model_client.transports.fake_rerank import calculate_word_overlap_score

TIMEOUT_SECONDS = 5.0
HALF = 0.5


def build_rerank_request(query: str, *texts: str) -> RerankRequest:
    return RerankRequest(
        model_name="fake-model",
        query=query,
        texts=texts,
        timeout_seconds=TIMEOUT_SECONDS,
    )


def test_fake_rerank_transport_satisfies_rerank_transport_protocol() -> None:
    assert isinstance(FakeRerankTransport(), RerankTransport)


def test_fake_rerank_transport_scores_texts_in_input_order() -> None:
    transport = FakeRerankTransport()
    reply = transport.send_rerank_request(
        build_rerank_request("배송 지연", "선적 서류", "배송 지연 보상", "배송 안내")
    )
    assert reply.scores == [0.0, 1.0, HALF]


def test_fake_rerank_transport_returns_no_scores_for_no_texts() -> None:
    transport = FakeRerankTransport()
    assert transport.send_rerank_request(build_rerank_request("배송")).scores == []


def test_fake_rerank_transport_records_received_requests() -> None:
    transport = FakeRerankTransport()
    request = build_rerank_request("배송", "배송 안내")
    transport.send_rerank_request(request)
    assert transport.received_requests == [request]


def test_calculate_word_overlap_score_returns_zero_for_blank_query() -> None:
    assert calculate_word_overlap_score("  ", "배송 안내") == 0.0


def test_calculate_word_overlap_score_ignores_case() -> None:
    assert calculate_word_overlap_score("Delay", "delay notice") == 1.0


@pytest.mark.parametrize(
    ("query", "text", "expected_score"),
    [
        ("가 나", "다 라", 0.0),
        ("가 나", "가 다", HALF),
        ("가 나", "나 가 다", 1.0),
        ("가 가", "가", 1.0),
    ],
)
def test_calculate_word_overlap_score_uses_share_of_query_words(
    query: str, text: str, expected_score: float
) -> None:
    assert calculate_word_overlap_score(query, text) == expected_score
