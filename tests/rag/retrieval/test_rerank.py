import pytest

from kant4.model_client.transports import count_whitespace_tokens
from kant4.rag.retrieval import RerankStep
from kant4.shared_model.errors import RetrievalError
from tests.model_client.builders import build_reranker
from tests.model_client.failing_transports import (
    ConnectionFailureRerankTransport,
    TimeoutRerankTransport,
)
from tests.rag.builders import (
    SMALL_CHUNK_TOKEN_LIMIT,
    ScriptedReranker,
    build_chunk,
    build_retrieved_chunks,
)

CANDIDATES = build_retrieved_chunks(
    [
        build_chunk("doc-1#0", "사업 보고서 개요"),
        build_chunk("doc-2#0", "소각 예정일 안내"),
        build_chunk("doc-3#0", "소각 예정일 금액 안내"),
    ]
)


def test_rerank_chunks_orders_candidates_by_reranker_score() -> None:
    ranked = RerankStep(build_reranker(), count_whitespace_tokens).rerank_chunks(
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
    ranked = RerankStep(
        ScriptedReranker([0.1, 0.9, 0.5]), count_whitespace_tokens
    ).rerank_chunks("질문", CANDIDATES, 3)
    assert [(item.chunk.chunk_id, item.score) for item in ranked] == [
        ("doc-2#0", 0.9),
        ("doc-3#0", 0.5),
        ("doc-1#0", 0.1),
    ]


def test_rerank_chunks_cuts_result_to_limit() -> None:
    ranked = RerankStep(
        ScriptedReranker([0.1, 0.9, 0.5]), count_whitespace_tokens
    ).rerank_chunks("질문", CANDIDATES, 1)
    assert [item.chunk.chunk_id for item in ranked] == ["doc-2#0"]


def test_rerank_chunks_breaks_ties_by_chunk_id() -> None:
    ranked = RerankStep(
        ScriptedReranker([0.5, 0.5, 0.5]), count_whitespace_tokens
    ).rerank_chunks("질문", CANDIDATES, 3)
    assert [item.chunk.chunk_id for item in ranked] == [
        "doc-1#0",
        "doc-2#0",
        "doc-3#0",
    ]


def test_rerank_chunks_skips_reranker_call_without_candidates() -> None:
    reranker = ScriptedReranker([])
    assert (
        RerankStep(reranker, count_whitespace_tokens).rerank_chunks("질문", [], 3) == []
    )
    assert reranker.call_count == 0


@pytest.mark.parametrize(
    "transport", [ConnectionFailureRerankTransport(), TimeoutRerankTransport()]
)
def test_rerank_chunks_wraps_reranker_failure_as_retrieval_error(
    transport: ConnectionFailureRerankTransport | TimeoutRerankTransport,
) -> None:
    step = RerankStep(build_reranker(transport), count_whitespace_tokens)
    with pytest.raises(RetrievalError):
        step.rerank_chunks("질문", CANDIDATES, 3)


def test_rerank_chunks_rejects_score_count_that_differs_from_candidates() -> None:
    step = RerankStep(ScriptedReranker([0.1]), count_whitespace_tokens)
    with pytest.raises(RetrievalError, match="점수 개수"):
        step.rerank_chunks("질문", CANDIDATES, 3)


def build_words(word_count: int) -> str:
    return " ".join(["word"] * word_count)


def test_rerank_chunks_accepts_an_input_exactly_at_the_limit() -> None:
    reranker = ScriptedReranker([0.5])
    candidates = build_retrieved_chunks(
        [build_chunk("doc-1#0", build_words(SMALL_CHUNK_TOKEN_LIMIT - 2))]
    )
    ranked = RerankStep(reranker, count_whitespace_tokens).rerank_chunks(
        build_words(2), candidates, 1
    )
    assert len(ranked) == 1
    assert reranker.call_count == 1


def test_rerank_chunks_rejects_an_over_limit_candidate_without_calling_model() -> None:
    reranker = ScriptedReranker([0.5, 0.5])
    candidates = build_retrieved_chunks(
        [
            build_chunk("doc-1#0", "짧은 본문"),
            build_chunk("doc-2#0", build_words(SMALL_CHUNK_TOKEN_LIMIT + 1)),
        ]
    )
    step = RerankStep(reranker, count_whitespace_tokens)
    with pytest.raises(RetrievalError, match="2번째 후보") as error_info:
        step.rerank_chunks("질문", candidates, 2)
    assert f"한도 {SMALL_CHUNK_TOKEN_LIMIT}" in error_info.value.message
    assert reranker.call_count == 0


def test_rerank_chunks_counts_the_question_toward_the_limit() -> None:
    reranker = ScriptedReranker([0.5])
    candidates = build_retrieved_chunks(
        [build_chunk("doc-1#0", build_words(SMALL_CHUNK_TOKEN_LIMIT - 2))]
    )
    step = RerankStep(reranker, count_whitespace_tokens)
    with pytest.raises(RetrievalError, match="질문 3"):
        step.rerank_chunks(build_words(3), candidates, 1)
    assert reranker.call_count == 0
