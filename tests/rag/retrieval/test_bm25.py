from kant4.rag.retrieval import Bm25Searcher
from tests.rag.builders import FIXTURE_INDEX_NAME, build_indexed_fixture


def test_search_chunks_returns_only_chunks_sharing_words_with_query() -> None:
    indexed = build_indexed_fixture()
    ranked = Bm25Searcher(indexed.store, FIXTURE_INDEX_NAME).search_chunks(
        "컨테이너 매출액", 10
    )
    assert ranked
    assert {item.chunk.doc_id for item in ranked} == {"다라해운_사업보고서"}
    assert [item.rank for item in ranked] == list(range(1, len(ranked) + 1))


def test_search_chunks_returns_empty_list_when_no_word_matches() -> None:
    indexed = build_indexed_fixture()
    searcher = Bm25Searcher(indexed.store, FIXTURE_INDEX_NAME)
    assert searcher.search_chunks("전혀없는말뭉치", 10) == []


def test_search_chunks_limits_result_count() -> None:
    indexed = build_indexed_fixture()
    ranked = Bm25Searcher(indexed.store, FIXTURE_INDEX_NAME).search_chunks("용역", 1)
    assert len(ranked) == 1
