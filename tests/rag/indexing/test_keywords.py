import pytest

from kant4.rag.indexing.keywords import Bm25KeywordIndex, split_into_keywords
from tests.rag.builders import build_chunk


def build_index(texts: list[str]) -> Bm25KeywordIndex:
    return Bm25KeywordIndex(
        [build_chunk(f"doc#{number}", text) for number, text in enumerate(texts)]
    )


@pytest.mark.parametrize(
    ("text", "expected_keywords"),
    [
        ("주식 소각, 결정!", ["주식", "소각", "결정"]),
        ("LG전자 | 2025-07-31", ["lg전자", "2025", "07", "31"]),
        ("| --- | --- |", []),
        ("", []),
    ],
)
def test_split_into_keywords_splits_on_spaces_and_punctuation(
    text: str, expected_keywords: list[str]
) -> None:
    assert split_into_keywords(text) == expected_keywords


def test_score_chunks_ranks_chunk_containing_query_terms_highest() -> None:
    index = build_index(["주식 소각 결정", "사업 보고서 매출", "소각 예정 금액"])
    scores = index.score_chunks(["주식", "소각"])
    assert scores[0] > scores[2] > scores[1]
    assert scores[1] == 0.0


def test_score_chunks_weighs_rare_terms_above_common_terms() -> None:
    index = build_index(["공시 희귀어", "공시 일반", "공시 보통", "공시 흔함"])
    rare_scores = index.score_chunks(["희귀어"])
    common_scores = index.score_chunks(["공시"])
    assert rare_scores[0] > common_scores[0]


def test_score_chunks_counts_repeated_query_terms_once() -> None:
    index = build_index(["주식 소각", "매출 보고"])
    assert index.score_chunks(["주식", "주식"]) == index.score_chunks(["주식"])


def test_score_chunks_prefers_shorter_chunk_for_same_term_frequency() -> None:
    index = build_index(["소각 하나", "소각 하나 둘 셋 넷 다섯 여섯 일곱"])
    scores = index.score_chunks(["소각"])
    assert scores[0] > scores[1]


def test_score_chunks_returns_zero_scores_for_unknown_terms() -> None:
    index = build_index(["주식 소각"])
    assert index.score_chunks(["없는단어"]) == [0.0]
    assert index.score_chunks([]) == [0.0]


def test_score_chunks_handles_index_without_chunks() -> None:
    assert build_index([]).score_chunks(["주식"]) == []


def test_score_chunks_handles_chunks_without_keywords() -> None:
    assert build_index(["| --- |"]).score_chunks(["주식"]) == [0.0]
