import pytest
from pydantic import ValidationError

from kant4.shared_model.types import (
    RetrievalMode,
    RetrievalRequest,
    RetrievalResult,
    RetrievedChunk,
)
from tests.shared_model.factories import build_chunk

MINIMUM_RETRIEVAL_COUNT = 1
MAXIMUM_RETRIEVAL_COUNT = 50


def test_retrieval_mode_enumerates_expected_values() -> None:
    assert [mode.value for mode in RetrievalMode] == [
        "naive",
        "hybrid",
        "hybrid_rerank",
    ]


@pytest.mark.parametrize("count", [MINIMUM_RETRIEVAL_COUNT, MAXIMUM_RETRIEVAL_COUNT])
def test_retrieval_request_accepts_count_on_boundary(count: int) -> None:
    request = RetrievalRequest(query="질문", mode=RetrievalMode.HYBRID, k=count)
    assert request.k == count


@pytest.mark.parametrize(
    "count", [MINIMUM_RETRIEVAL_COUNT - 1, MAXIMUM_RETRIEVAL_COUNT + 1]
)
def test_retrieval_request_rejects_count_outside_range(count: int) -> None:
    with pytest.raises(ValidationError):
        RetrievalRequest(query="질문", mode=RetrievalMode.HYBRID, k=count)


def test_retrieval_request_rejects_empty_query() -> None:
    with pytest.raises(ValidationError):
        RetrievalRequest(query="", mode=RetrievalMode.NAIVE, k=MINIMUM_RETRIEVAL_COUNT)


def test_retrieval_request_rejects_unknown_mode() -> None:
    with pytest.raises(ValidationError):
        RetrievalRequest.model_validate({"query": "질문", "mode": "unknown", "k": 1})


def test_retrieved_chunk_rejects_rank_below_one() -> None:
    with pytest.raises(ValidationError):
        RetrievedChunk(rank=0, score=0.5, chunk=build_chunk())


def test_retrieval_result_defaults_latency_to_none() -> None:
    result = RetrievalResult(
        mode=RetrievalMode.NAIVE, k=MINIMUM_RETRIEVAL_COUNT, chunks=[]
    )
    assert result.latency_ms is None
    assert result.chunks == []
