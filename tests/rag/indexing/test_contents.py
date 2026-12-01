import pytest

from kant4.rag.indexing.contents import (
    ChunkKeywordRanker,
    IndexContents,
    calculate_cosine_similarity,
)
from kant4.shared_model.errors import IngestError, RetrievalError
from tests.rag.builders import build_chunk

RESULT_LIMIT = 2


def build_contents() -> IndexContents:
    chunks = [
        build_chunk("doc-a#0", "주식 소각 결정"),
        build_chunk("doc-b#0", "사업 보고서 매출"),
        build_chunk("doc-c#0", "소각 예정 금액"),
    ]
    return IndexContents(chunks, [[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])


def test_calculate_cosine_similarity_returns_one_for_same_direction() -> None:
    assert calculate_cosine_similarity([2.0, 0.0], [5.0, 0.0]) == pytest.approx(1.0)


def test_calculate_cosine_similarity_returns_zero_for_orthogonal_vectors() -> None:
    assert calculate_cosine_similarity([1.0, 0.0], [0.0, 3.0]) == pytest.approx(0.0)


def test_calculate_cosine_similarity_returns_zero_for_zero_vector() -> None:
    assert calculate_cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_rank_by_vector_orders_by_similarity_with_consecutive_ranks() -> None:
    ranked = build_contents().rank_by_vector([1.0, 0.0], 10)
    assert [item.chunk.chunk_id for item in ranked] == [
        "doc-a#0",
        "doc-c#0",
        "doc-b#0",
    ]
    assert [item.rank for item in ranked] == [1, 2, 3]
    assert ranked[0].score > ranked[1].score > ranked[2].score


def test_rank_by_vector_limits_result_count() -> None:
    ranked = build_contents().rank_by_vector([1.0, 0.0], RESULT_LIMIT)
    assert len(ranked) == RESULT_LIMIT


def test_rank_by_vector_breaks_ties_by_chunk_id() -> None:
    contents = IndexContents(
        [build_chunk("doc-b#0"), build_chunk("doc-a#0")], [[1.0, 0.0], [1.0, 0.0]]
    )
    ranked = contents.rank_by_vector([1.0, 0.0], 10)
    assert [item.chunk.chunk_id for item in ranked] == ["doc-a#0", "doc-b#0"]


def test_rank_by_vector_rejects_query_with_other_dimension() -> None:
    with pytest.raises(RetrievalError, match="차원"):
        build_contents().rank_by_vector([1.0, 0.0, 0.0], 3)


def test_rank_by_vector_returns_empty_result_for_empty_contents() -> None:
    assert IndexContents([], []).rank_by_vector([1.0, 0.0], 3) == []


def test_rank_by_keywords_returns_only_chunks_with_matches() -> None:
    ranked = build_contents().rank_by_keywords("소각", 10)
    assert [item.chunk.chunk_id for item in ranked] == ["doc-a#0", "doc-c#0"]
    assert [item.rank for item in ranked] == [1, 2]
    assert all(item.score > 0 for item in ranked)


def test_rank_by_keywords_returns_empty_result_without_matches() -> None:
    assert build_contents().rank_by_keywords("전혀없는말", 10) == []


def test_rank_by_keywords_limits_result_count() -> None:
    assert len(build_contents().rank_by_keywords("소각", 1)) == 1


def test_contents_reject_different_chunk_and_vector_counts() -> None:
    with pytest.raises(IngestError, match="청크 수와 벡터 수"):
        IndexContents([build_chunk()], [])


def test_contents_reject_vectors_with_different_dimensions() -> None:
    with pytest.raises(IngestError, match="벡터 차원"):
        IndexContents([build_chunk("doc#0"), build_chunk("doc#1")], [[1.0, 0.0], [1.0]])


def test_chunk_keyword_ranker_orders_by_score_without_unmatched_chunks() -> None:
    chunks = [
        build_chunk("doc-a#0", "주식 소각 결정 주식"),
        build_chunk("doc-b#0", "주식 보고서 매출"),
        build_chunk("doc-c#0", "관련 없는 문장"),
    ]
    ranked = ChunkKeywordRanker(chunks).rank_chunks("주식 소각", 10)
    assert [item.chunk.chunk_id for item in ranked] == ["doc-a#0", "doc-b#0"]
    assert [item.rank for item in ranked] == [1, 2]
    assert ranked[0].score > ranked[1].score > 0.0


def test_chunk_keyword_ranker_returns_nothing_without_any_chunk() -> None:
    assert ChunkKeywordRanker([]).rank_chunks("주식", 5) == []
