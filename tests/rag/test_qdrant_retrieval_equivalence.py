from dataclasses import dataclass
from pathlib import Path

import pytest

from kant4.model_client.transports import count_whitespace_tokens
from kant4.rag.indexing import IndexStore, JsonFileIndexStore, RagIndexer
from kant4.rag.retrieval import (
    Bm25Searcher,
    DenseSearcher,
    HybridSearcher,
    ModeRetriever,
    RerankStep,
)
from kant4.shared_model.types import (
    IndexBuildRequest,
    IndexManifest,
    RetrievalMode,
    RetrievalRequest,
    RetrievedChunk,
)
from tests.model_client.builders import (
    TEST_ROOMY_RERANK_INPUT_TOKENS,
    build_embedder,
    build_reranker,
)
from tests.rag.builders import (
    FIXTURE_DOCUMENTS_DIR,
    FIXTURE_INDEX_NAME,
    build_request_context,
)
from tests.rag.conformance import assert_retriever_conforms
from tests.rag.indexing.qdrant_builders import build_memory_qdrant_store

QUESTIONS = [
    "가나전자 주식 소각 예정일은 언제인가요?",
    "다라해운 사업 보고서 매출",
    "자기주식 소각 결정",
    "전혀 관계없는 질문",
]
RETRIEVAL_COUNT = 5


@dataclass(frozen=True)
class RetrieverPair:
    json_retriever: ModeRetriever
    qdrant_retriever: ModeRetriever
    json_manifest: IndexManifest
    qdrant_manifest: IndexManifest


def build_retriever_on_store(store: IndexStore) -> tuple[ModeRetriever, IndexManifest]:
    embedder = build_embedder()
    manifest = RagIndexer(embedder, store).build_index(
        IndexBuildRequest(
            documents_dir=FIXTURE_DOCUMENTS_DIR, index_name=FIXTURE_INDEX_NAME
        )
    )
    dense_searcher = DenseSearcher(embedder, store, FIXTURE_INDEX_NAME)
    retriever = ModeRetriever(
        manifest,
        dense_searcher,
        HybridSearcher(dense_searcher, Bm25Searcher(store, FIXTURE_INDEX_NAME)),
        RerankStep(
            build_reranker(max_input_tokens=TEST_ROOMY_RERANK_INPUT_TOKENS),
            count_whitespace_tokens,
        ),
    )
    return retriever, manifest


@pytest.fixture
def retriever_pair(tmp_path: Path) -> RetrieverPair:
    json_retriever, json_manifest = build_retriever_on_store(
        JsonFileIndexStore(tmp_path / "index")
    )
    qdrant_retriever, qdrant_manifest = build_retriever_on_store(
        build_memory_qdrant_store()
    )
    return RetrieverPair(
        json_retriever, qdrant_retriever, json_manifest, qdrant_manifest
    )


def list_chunk_ids(chunks: list[RetrievedChunk]) -> list[str]:
    return [item.chunk.chunk_id for item in chunks]


def test_qdrant_index_has_the_same_manifest_content_as_the_json_index(
    retriever_pair: RetrieverPair,
) -> None:
    json_manifest = retriever_pair.json_manifest
    qdrant_manifest = retriever_pair.qdrant_manifest
    assert (
        qdrant_manifest.model_copy(update={"created_at": json_manifest.created_at})
        == json_manifest
    )


@pytest.mark.parametrize("mode", list(RetrievalMode))
@pytest.mark.parametrize("question", QUESTIONS)
async def test_qdrant_store_ranks_chunks_like_the_json_store(
    retriever_pair: RetrieverPair, mode: RetrievalMode, question: str
) -> None:
    request = RetrievalRequest(query=question, mode=mode, k=RETRIEVAL_COUNT)
    context = build_request_context()
    json_result = await retriever_pair.json_retriever.retrieve_chunks(request, context)
    qdrant_result = await retriever_pair.qdrant_retriever.retrieve_chunks(
        request, context
    )
    assert list_chunk_ids(qdrant_result.chunks) == list_chunk_ids(json_result.chunks)
    assert [item.chunk for item in qdrant_result.chunks] == [
        item.chunk for item in json_result.chunks
    ]


@pytest.mark.parametrize("mode", [RetrievalMode.NAIVE, RetrievalMode.HYBRID])
async def test_qdrant_store_returns_a_non_empty_ranking_for_a_matching_question(
    retriever_pair: RetrieverPair, mode: RetrievalMode
) -> None:
    request = RetrievalRequest(query=QUESTIONS[0], mode=mode, k=RETRIEVAL_COUNT)
    result = await retriever_pair.qdrant_retriever.retrieve_chunks(
        request, build_request_context()
    )
    assert result.chunks


async def test_qdrant_backed_retriever_conforms_to_the_retriever_contract(
    retriever_pair: RetrieverPair,
) -> None:
    await assert_retriever_conforms(retriever_pair.qdrant_retriever, QUESTIONS[0])
