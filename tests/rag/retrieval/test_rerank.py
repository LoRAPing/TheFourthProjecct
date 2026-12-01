import pytest

from kant4.rag.retrieval import RerankStep
from kant4.shared_model.errors import RetrievalError
from tests.model_client.builders import build_reranker
from tests.model_client.failing_transports import (
    ConnectionFailureRerankTransport,
    TimeoutRerankTransport,
)
from tests.rag.builders import ScriptedReranker, build_chunk, build_retrieved_chunks

CANDIDATES = build_retrieved_chunks(
    [
        build_chunk("doc-1#0", "사업 보고서 개요"),
        build_chunk("doc-2#0", "소각 예정일 안내"),
        build_chunk("doc-3#0", "소각 예정일 금액 안내"),
    ]
)


def test_rerank_chunks_orders_candidates_by_reranker_score() -> None:
    ranked = RerankStep(build_reranker()).rerank_chunks(
        "소각 예정일 금액", CANDIDATES, 3
    )
    assert [item.chunk.chunk_id for item in ranked] == [
        "doc-3#0",
        "doc-2#0",
        "doc-1#0",
    ]
    assert [item.rank for item in ranked] == [1, 2, 3]
    assert ranked[0].score > ranked[1].score > ranked[2].score


def test_rerank_chunks_replaces_earlier_scores_with_reranker_scores() -> None:
    ranked = RerankStep(ScriptedReranker([0.1, 0.9, 0.5])).rerank_chunks(
        "질문", CANDIDATES, 3
    )
    assert [(item.chunk.chunk_id, item.score) for item in ranked] == [
        ("doc-2#0", 0.9),
        ("doc-3#0", 0.5),
        ("doc-1#0", 0.1),
    ]


def test_rerank_chunks_cuts_result_to_limit() -> None:
    ranked = RerankStep(ScriptedReranker([0.1, 0.9, 0.5])).rerank_chunks(
        "질문", CANDIDATES, 1
    )
    assert [item.chunk.chunk_id for item in ranked] == ["doc-2#0"]


def test_rerank_chunks_breaks_ties_by_chunk_id() -> None:
    ranked = RerankStep(ScriptedReranker([0.5, 0.5, 0.5])).rerank_chunks(
        "질문", CANDIDATES, 3
    )
    assert [item.chunk.chunk_id for item in ranked] == [
        "doc-1#0",
        "doc-2#0",
        "doc-3#0",
    ]


def test_rerank_chunks_skips_reranker_call_without_candidates() -> None:
    reranker = ScriptedReranker([])
    assert RerankStep(reranker).rerank_chunks("질문", [], 3) == []
    assert reranker.call_count == 0


@pytest.mark.parametrize(
    "transport", [ConnectionFailureRerankTransport(), TimeoutRerankTransport()]
)
def test_rerank_chunks_wraps_reranker_failure_as_retrieval_error(
    transport: ConnectionFailureRerankTransport | TimeoutRerankTransport,
) -> None:
    step = RerankStep(build_reranker(transport))
    with pytest.raises(RetrievalError):
        step.rerank_chunks("질문", CANDIDATES, 3)


def test_rerank_chunks_rejects_score_count_that_differs_from_candidates() -> None:
    step = RerankStep(ScriptedReranker([0.1]))
    with pytest.raises(RetrievalError, match="점수 개수"):
        step.rerank_chunks("질문", CANDIDATES, 3)
