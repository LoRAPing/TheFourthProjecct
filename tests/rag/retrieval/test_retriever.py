from dataclasses import replace

import pytest

from kant4.rag.indexing import InMemoryIndexStore
from kant4.rag.retrieval import Bm25Searcher, DenseSearcher, HybridSearcher
from kant4.shared_model.errors import RetrievalError
from kant4.shared_model.interfaces import Retriever
from kant4.shared_model.types import RetrievalMode, RetrievalRequest
from tests.model_client.builders import build_embedder, build_reranker
from tests.model_client.conformance import build_text_over_limit
from tests.model_client.failing_transports import (
    ConnectionFailureEmbeddingTransport,
    ConnectionFailureRerankTransport,
    TimeoutEmbeddingTransport,
)
from tests.rag.builders import (
    FIXTURE_INDEX_NAME,
    build_indexed_fixture,
    build_mode_retriever,
    build_request_context,
    write_index_with_default_manifest,
)
from tests.rag.conformance import (
    assert_retrieval_result_follows_contract,
    assert_retriever_conforms,
    assert_retriever_rejects_over_limit_query,
    assert_retriever_rejects_unknown_mode,
    assert_retriever_wraps_embedder_failure,
)

QUERY = "가나전자 소각 예정일"


RESULT_COUNT = 2


def build_request(mode: RetrievalMode, count: int = 3) -> RetrievalRequest:
    return RetrievalRequest(query=QUERY, mode=mode, k=count)


async def test_mode_retriever_conforms_to_retriever_contract() -> None:
    await assert_retriever_conforms(
        build_mode_retriever(build_indexed_fixture()), QUERY
    )


def test_mode_retriever_supports_all_three_modes() -> None:
    retriever = build_mode_retriever(build_indexed_fixture())
    assert isinstance(retriever, Retriever)
    assert set(retriever.supported_modes) == set(RetrievalMode)


def test_mode_retriever_exposes_the_injected_manifest_as_is() -> None:
    indexed = build_indexed_fixture()
    assert build_mode_retriever(indexed).index is indexed.manifest


@pytest.mark.parametrize("mode", list(RetrievalMode))
async def test_retrieve_chunks_echoes_mode_and_count_with_latency(
    mode: RetrievalMode,
) -> None:
    retriever = build_mode_retriever(build_indexed_fixture())
    result = await retriever.retrieve_chunks(
        build_request(mode, RESULT_COUNT), build_request_context()
    )
    assert_retrieval_result_follows_contract(result, mode, RESULT_COUNT)
    assert result.latency_ms is not None
    assert len(result.chunks) == RESULT_COUNT


async def test_retrieve_chunks_naive_returns_dense_ranking() -> None:
    indexed = build_indexed_fixture()
    result = await build_mode_retriever(indexed).retrieve_chunks(
        build_request(RetrievalMode.NAIVE), build_request_context()
    )
    expected = DenseSearcher(
        indexed.embedder, indexed.store, FIXTURE_INDEX_NAME
    ).search_chunks(QUERY, 3)
    assert result.chunks == expected


async def test_retrieve_chunks_hybrid_returns_fused_ranking() -> None:
    indexed = build_indexed_fixture()
    result = await build_mode_retriever(indexed).retrieve_chunks(
        build_request(RetrievalMode.HYBRID), build_request_context()
    )
    dense_searcher = DenseSearcher(indexed.embedder, indexed.store, FIXTURE_INDEX_NAME)
    expected = HybridSearcher(
        dense_searcher, Bm25Searcher(indexed.store, FIXTURE_INDEX_NAME)
    ).search_chunks(QUERY, 3)
    assert result.chunks == expected


async def test_retrieve_chunks_hybrid_rerank_orders_by_reranker_scores() -> None:
    indexed = build_indexed_fixture()
    result = await build_mode_retriever(indexed).retrieve_chunks(
        build_request(RetrievalMode.HYBRID_RERANK), build_request_context()
    )
    expected_scores = build_reranker().score_chunks(
        QUERY, [item.chunk.text for item in result.chunks]
    )
    assert [item.score for item in result.chunks] == expected_scores
    assert expected_scores == sorted(expected_scores, reverse=True)


@pytest.mark.parametrize("mode", list(RetrievalMode))
async def test_retrieve_chunks_returns_every_chunk_once_for_large_count(
    mode: RetrievalMode,
) -> None:
    indexed = build_indexed_fixture()
    result = await build_mode_retriever(indexed).retrieve_chunks(
        build_request(mode, 50), build_request_context()
    )
    assert len(result.chunks) <= indexed.manifest.chunk_count
    assert_retrieval_result_follows_contract(result, mode, 50)


@pytest.mark.parametrize("mode", list(RetrievalMode))
async def test_retrieve_chunks_returns_empty_result_for_empty_index(
    mode: RetrievalMode,
) -> None:
    indexed = build_indexed_fixture()
    empty_store = InMemoryIndexStore()
    write_index_with_default_manifest(empty_store, FIXTURE_INDEX_NAME, [], [])
    retriever = build_mode_retriever(replace(indexed, store=empty_store))
    result = await retriever.retrieve_chunks(
        build_request(mode), build_request_context()
    )
    assert result.chunks == []
    assert_retrieval_result_follows_contract(result, mode, 3)


async def test_retrieve_chunks_raises_retrieval_error_for_unknown_mode() -> None:
    retriever = build_mode_retriever(build_indexed_fixture())
    await assert_retriever_rejects_unknown_mode(retriever, QUERY)


async def test_retriever_rejects_over_limit_query_in_every_mode() -> None:
    indexed = build_indexed_fixture()
    await assert_retriever_rejects_over_limit_query(
        build_mode_retriever(indexed), build_text_over_limit(indexed.embedder)
    )


@pytest.mark.parametrize(
    "transport", [ConnectionFailureEmbeddingTransport(), TimeoutEmbeddingTransport()]
)
async def test_retriever_wraps_embedder_failure_in_every_mode(
    transport: ConnectionFailureEmbeddingTransport | TimeoutEmbeddingTransport,
) -> None:
    indexed = replace(build_indexed_fixture(), embedder=build_embedder(transport))
    await assert_retriever_wraps_embedder_failure(build_mode_retriever(indexed), QUERY)


async def test_retriever_wraps_reranker_failure_only_in_rerank_mode() -> None:
    indexed = replace(
        build_indexed_fixture(),
        reranker=build_reranker(ConnectionFailureRerankTransport()),
    )
    retriever = build_mode_retriever(indexed)
    for mode in (RetrievalMode.NAIVE, RetrievalMode.HYBRID):
        result = await retriever.retrieve_chunks(
            build_request(mode), build_request_context()
        )
        assert result.chunks
    with pytest.raises(RetrievalError):
        await retriever.retrieve_chunks(
            build_request(RetrievalMode.HYBRID_RERANK), build_request_context()
        )
