from collections.abc import Sequence

from kant4.rag.retrieval.bm25 import Bm25Searcher
from kant4.rag.retrieval.dense import DenseSearcher
from kant4.rag.retrieval.ranking import build_ranked_chunks
from kant4.shared_model.types import Chunk, RetrievedChunk

RRF_CONSTANT = 60
CANDIDATE_POOL_SIZE = 50


def fuse_rankings_by_rrf(
    rankings: Sequence[Sequence[RetrievedChunk]], limit: int
) -> list[RetrievedChunk]:
    fused_scores: dict[str, float] = {}
    chunks_by_id: dict[str, Chunk] = {}
    for ranking in rankings:
        for position, retrieved_chunk in enumerate(ranking, start=1):
            chunk_id = retrieved_chunk.chunk.chunk_id
            chunks_by_id.setdefault(chunk_id, retrieved_chunk.chunk)
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (
                RRF_CONSTANT + position
            )
    return build_ranked_chunks(
        [(chunks_by_id[chunk_id], score) for chunk_id, score in fused_scores.items()],
        limit,
    )


class HybridSearcher:
    def __init__(
        self, dense_searcher: DenseSearcher, bm25_searcher: Bm25Searcher
    ) -> None:
        self._dense_searcher = dense_searcher
        self._bm25_searcher = bm25_searcher

    def search_chunks(self, query: str, limit: int) -> list[RetrievedChunk]:
        dense_chunks = self._dense_searcher.search_chunks(query, CANDIDATE_POOL_SIZE)
        bm25_chunks = self._bm25_searcher.search_chunks(query, CANDIDATE_POOL_SIZE)
        return fuse_rankings_by_rrf([dense_chunks, bm25_chunks], limit)
