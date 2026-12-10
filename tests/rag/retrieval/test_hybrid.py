import pytest

from kant4.rag.indexing import InMemoryIndexStore
from kant4.rag.retrieval import (
    RRF_CONSTANT,
    Bm25Searcher,
    DenseSearcher,
    HybridSearcher,
    fuse_rankings_by_rrf,
)
from kant4.shared_model.types import Chunk, RetrievedChunk
from tests.rag.builders import (
    FixedQueryEmbedder,
    build_chunk,
    build_retrieved_chunks,
    write_index_with_default_manifest,
)

INDEX_NAME = "hybrid-index"
RESULT_LIMIT = 2


def build_ranking(*chunk_ids: str) -> list[RetrievedChunk]:
    return build_retrieved_chunks([build_chunk(chunk_id) for chunk_id in chunk_ids])


def build_hybrid_searcher() -> HybridSearcher:
    chunks: list[Chunk] = [
        build_chunk("doc-1#0", "alpha"),
        build_chunk("doc-2#0", "beta"),
        build_chunk("doc-3#0", "gamma"),
    ]
    store = InMemoryIndexStore()
    write_index_with_default_manifest(
        store, INDEX_NAME, chunks, [[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]]
    )
    dense_searcher = DenseSearcher(FixedQueryEmbedder([1.0, 0.0]), store, INDEX_NAME)
    return HybridSearcher(dense_searcher, Bm25Searcher(store, INDEX_NAME))


def test_fuse_rankings_by_rrf_sums_reciprocal_rank_scores() -> None:
    fused = fuse_rankings_by_rrf(
        [build_ranking("a#0", "b#0", "c#0"), build_ranking("c#0", "a#0")], 10
    )
    assert [item.chunk.chunk_id for item in fused] == ["a#0", "c#0", "b#0"]
    assert fused[0].score == pytest.approx(
        1 / (RRF_CONSTANT + 1) + 1 / (RRF_CONSTANT + 2)
    )
    assert fused[2].score == pytest.approx(1 / (RRF_CONSTANT + 2))
    assert [item.rank for item in fused] == [1, 2, 3]


def test_fuse_rankings_by_rrf_lists_each_chunk_once() -> None:
    fused = fuse_rankings_by_rrf(
        [build_ranking("a#0", "b#0"), build_ranking("a#0", "b#0")], 10
    )
    assert [item.chunk.chunk_id for item in fused] == ["a#0", "b#0"]


def test_fuse_rankings_by_rrf_breaks_ties_by_chunk_id() -> None:
    fused = fuse_rankings_by_rrf([build_ranking("b#0"), build_ranking("a#0")], 10)
    assert [item.chunk.chunk_id for item in fused] == ["a#0", "b#0"]


def test_fuse_rankings_by_rrf_cuts_result_to_limit() -> None:
    fused = fuse_rankings_by_rrf([build_ranking("a#0", "b#0", "c#0")], 2)
    assert [item.chunk.chunk_id for item in fused] == ["a#0", "b#0"]


def test_fuse_rankings_by_rrf_returns_empty_list_for_empty_rankings() -> None:
    assert fuse_rankings_by_rrf([[], []], 5) == []


def test_search_chunks_combines_dense_and_keyword_rankings() -> None:
    fused = build_hybrid_searcher().search_chunks("beta gamma", 3)
    assert [item.chunk.chunk_id for item in fused] == [
        "doc-2#0",
        "doc-3#0",
        "doc-1#0",
    ]


def test_search_chunks_keeps_dense_only_hits_when_no_keyword_matches() -> None:
    fused = build_hybrid_searcher().search_chunks("unknown", 3)
    assert [item.chunk.chunk_id for item in fused] == [
        "doc-1#0",
        "doc-3#0",
        "doc-2#0",
    ]


def test_search_chunks_limits_result_count() -> None:
    ranked = build_hybrid_searcher().search_chunks("beta gamma", RESULT_LIMIT)
    assert len(ranked) == RESULT_LIMIT
