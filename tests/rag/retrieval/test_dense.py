import pytest

from kant4.rag.retrieval import DenseSearcher
from kant4.shared_model.errors import (
    InvalidInputError,
    ModelCallError,
    RetrievalError,
)
from tests.model_client.builders import build_embedder
from tests.model_client.conformance import build_text_over_limit
from tests.model_client.failing_transports import (
    ConnectionFailureEmbeddingTransport,
    TimeoutEmbeddingTransport,
)
from tests.rag.builders import (
    FIXTURE_INDEX_NAME,
    IndexedFixture,
    build_indexed_fixture,
)

RESULT_LIMIT = 3


def build_searcher(indexed: IndexedFixture) -> DenseSearcher:
    return DenseSearcher(indexed.embedder, indexed.store, FIXTURE_INDEX_NAME)


def test_search_chunks_ranks_chunk_with_same_words_as_query_first() -> None:
    indexed = build_indexed_fixture()
    keyword_hits = indexed.store.search_by_keywords(
        FIXTURE_INDEX_NAME, "소각 예정일", 1
    )
    target_chunk = keyword_hits[0].chunk
    ranked = build_searcher(indexed).search_chunks(target_chunk.text, 5)
    assert ranked[0].chunk == target_chunk
    assert ranked[0].rank == 1


def test_search_chunks_limits_count_and_numbers_ranks_from_one() -> None:
    searcher = build_searcher(build_indexed_fixture())
    ranked = searcher.search_chunks("매출 비중", RESULT_LIMIT)
    assert len(ranked) == RESULT_LIMIT
    assert [item.rank for item in ranked] == [1, 2, 3]
    assert ranked[0].score >= ranked[1].score >= ranked[2].score


def test_search_chunks_wraps_embedder_call_failure_as_retrieval_error() -> None:
    indexed = build_indexed_fixture()
    failing_embedder = build_embedder(ConnectionFailureEmbeddingTransport())
    searcher = DenseSearcher(failing_embedder, indexed.store, FIXTURE_INDEX_NAME)
    with pytest.raises(RetrievalError) as raised:
        searcher.search_chunks("질문", 3)
    assert isinstance(raised.value.__cause__, ModelCallError)


def test_search_chunks_wraps_embedder_timeout_as_retrieval_error() -> None:
    indexed = build_indexed_fixture()
    timing_out_embedder = build_embedder(TimeoutEmbeddingTransport())
    searcher = DenseSearcher(timing_out_embedder, indexed.store, FIXTURE_INDEX_NAME)
    with pytest.raises(RetrievalError):
        searcher.search_chunks("질문", 3)


def test_search_chunks_lets_over_limit_query_error_through() -> None:
    indexed = build_indexed_fixture()
    with pytest.raises(InvalidInputError):
        build_searcher(indexed).search_chunks(
            build_text_over_limit(indexed.embedder), 3
        )
