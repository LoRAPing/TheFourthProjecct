import asyncio
import time
from collections.abc import Callable, Sequence

from kant4.rag.retrieval.dense import DenseSearcher
from kant4.rag.retrieval.hybrid import CANDIDATE_POOL_SIZE, HybridSearcher
from kant4.rag.retrieval.rerank import RerankStep
from kant4.shared_model.errors import RetrievalError
from kant4.shared_model.types import (
    IndexManifest,
    RequestContext,
    RetrievalMode,
    RetrievalRequest,
    RetrievalResult,
    RetrievedChunk,
)

MILLISECONDS_PER_SECOND = 1000.0

SearchStrategy = Callable[[str, int], list[RetrievedChunk]]


class ModeRetriever:
    def __init__(
        self,
        index: IndexManifest,
        dense_searcher: DenseSearcher,
        hybrid_searcher: HybridSearcher,
        rerank_step: RerankStep,
    ) -> None:
        self._index = index
        self._hybrid_searcher = hybrid_searcher
        self._rerank_step = rerank_step
        self._strategies: dict[RetrievalMode, SearchStrategy] = {
            RetrievalMode.NAIVE: dense_searcher.search_chunks,
            RetrievalMode.HYBRID: hybrid_searcher.search_chunks,
            RetrievalMode.HYBRID_RERANK: self._search_with_rerank,
        }

    @property
    def supported_modes(self) -> Sequence[RetrievalMode]:
        return tuple(self._strategies)

    @property
    def index(self) -> IndexManifest:
        return self._index

    async def retrieve_chunks(
        self, request: RetrievalRequest, ctx: RequestContext
    ) -> RetrievalResult:
        strategy = self._strategies.get(request.mode)
        if strategy is None:
            raise RetrievalError(f"지원하지 않는 검색 방식: {request.mode}")
        started_at = time.perf_counter()
        chunks = await asyncio.to_thread(strategy, request.query, request.k)
        elapsed_ms = (time.perf_counter() - started_at) * MILLISECONDS_PER_SECOND
        return RetrievalResult(
            mode=request.mode, k=request.k, chunks=chunks, latency_ms=elapsed_ms
        )

    def _search_with_rerank(self, query: str, limit: int) -> list[RetrievedChunk]:
        candidates = self._hybrid_searcher.search_chunks(query, CANDIDATE_POOL_SIZE)
        return self._rerank_step.rerank_chunks(query, candidates, limit)
