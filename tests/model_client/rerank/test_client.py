import pytest

from kant4.model_client.rerank import TransportBackedReranker
from kant4.model_client.transports import (
    FakeRerankTransport,
    RerankReply,
    RerankRequest,
)
from kant4.shared_model.errors import ModelCallError
from tests.model_client.builders import (
    TEST_MAX_INPUT_TOKENS,
    TEST_RERANK_MODEL_NAME,
    TEST_TIMEOUT_SECONDS,
    build_reranker,
)
from tests.model_client.conformance import (
    assert_reranker_conforms,
    assert_reranker_converts_call_failure,
    assert_reranker_converts_timeout,
)
from tests.model_client.failing_transports import (
    ConnectionFailureRerankTransport,
    TimeoutRerankTransport,
)

TWO_TEXTS = ["배송 지연 보상", "선적 서류"]


class FixedRerankTransport:
    def __init__(self, scores: list[float]) -> None:
        self._scores = scores

    def send_rerank_request(self, request: RerankRequest) -> RerankReply:
        return RerankReply(scores=self._scores)


def test_transport_backed_reranker_conforms_to_reranker_contract() -> None:
    assert_reranker_conforms(build_reranker())


def test_transport_backed_reranker_converts_timeout() -> None:
    assert_reranker_converts_timeout(build_reranker(TimeoutRerankTransport()))


def test_transport_backed_reranker_converts_call_failure() -> None:
    assert_reranker_converts_call_failure(
        build_reranker(ConnectionFailureRerankTransport())
    )


def test_reranker_id_contains_model_name_and_max_input_tokens() -> None:
    reranker = build_reranker()
    assert (
        reranker.reranker_id == f"{TEST_RERANK_MODEL_NAME}|max={TEST_MAX_INPUT_TOKENS}"
    )
    assert reranker.max_input_tokens == TEST_MAX_INPUT_TOKENS


def test_score_chunks_sends_query_texts_and_timeout_to_transport() -> None:
    transport = FakeRerankTransport()
    build_reranker(transport).score_chunks("배송 지연", TWO_TEXTS)
    request = transport.received_requests[0]
    assert request.query == "배송 지연"
    assert request.texts == tuple(TWO_TEXTS)
    assert request.timeout_seconds == TEST_TIMEOUT_SECONDS
    assert request.model_name == TEST_RERANK_MODEL_NAME


def test_score_chunks_returns_empty_list_without_calling_transport() -> None:
    transport = FakeRerankTransport()
    assert build_reranker(transport).score_chunks("배송", []) == []
    assert transport.received_requests == []


def test_score_chunks_converts_scores_to_floats() -> None:
    reranker = build_reranker(FixedRerankTransport([1.0, 0.25]))
    assert reranker.score_chunks("배송", TWO_TEXTS) == [1.0, 0.25]


def test_score_chunks_rejects_wrong_number_of_scores() -> None:
    reranker = build_reranker(FixedRerankTransport([1.0]))
    with pytest.raises(ModelCallError, match="개수"):
        reranker.score_chunks("배송", TWO_TEXTS)


def test_transport_backed_reranker_is_constructible_directly() -> None:
    reranker = TransportBackedReranker(
        FakeRerankTransport(), "other-rerank", TEST_MAX_INPUT_TOKENS, 1.0
    )
    assert reranker.reranker_id.startswith("other-rerank|")
