import math
from collections.abc import Sequence

from kant4.rag.indexing.keywords import Bm25KeywordIndex, split_into_keywords
from kant4.shared_model.errors import IngestError, RetrievalError
from kant4.shared_model.types import Chunk, RetrievedChunk


def calculate_cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    left_length = math.sqrt(math.fsum(value * value for value in left))
    right_length = math.sqrt(math.fsum(value * value for value in right))
    if left_length == 0.0 or right_length == 0.0:
        return 0.0
    dot_product = math.fsum(
        left_value * right_value
        for left_value, right_value in zip(left, right, strict=True)
    )
    return dot_product / (left_length * right_length)


def rank_scored_chunks(
    scored_chunks: Sequence[tuple[Chunk, float]], limit: int
) -> list[RetrievedChunk]:
    ordered_chunks = sorted(
        scored_chunks, key=lambda pair: (-pair[1], pair[0].chunk_id)
    )[:limit]
    return [
        RetrievedChunk(rank=rank, score=score, chunk=chunk)
        for rank, (chunk, score) in enumerate(ordered_chunks, start=1)
    ]


class ChunkKeywordRanker:
    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = list(chunks)
        self._keyword_index = Bm25KeywordIndex(self._chunks)

    def rank_chunks(self, query_text: str, limit: int) -> list[RetrievedChunk]:
        scores = self._keyword_index.score_chunks(split_into_keywords(query_text))
        scored_chunks = [
            (chunk, score)
            for chunk, score in zip(self._chunks, scores, strict=True)
            if score > 0.0
        ]
        return rank_scored_chunks(scored_chunks, limit)


class IndexContents:
    def __init__(
        self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]
    ) -> None:
        if len(chunks) != len(vectors):
            raise IngestError(
                f"청크 수와 벡터 수가 다르다 ({len(chunks)} != {len(vectors)})"
            )
        dimensions = {len(vector) for vector in vectors}
        if len(dimensions) > 1:
            raise IngestError("벡터 차원이 서로 다르다")
        self._chunks = list(chunks)
        self._vectors = [list(vector) for vector in vectors]
        self._dimension = dimensions.pop() if dimensions else 0
        self._keyword_ranker = ChunkKeywordRanker(self._chunks)

    def rank_by_vector(
        self, query_vector: Sequence[float], limit: int
    ) -> list[RetrievedChunk]:
        if self._chunks and len(query_vector) != self._dimension:
            raise RetrievalError(
                f"질문 벡터 차원이 색인과 다르다 "
                f"({len(query_vector)} != {self._dimension})"
            )
        scored_chunks = [
            (chunk, calculate_cosine_similarity(query_vector, vector))
            for chunk, vector in zip(self._chunks, self._vectors, strict=True)
        ]
        return rank_scored_chunks(scored_chunks, limit)

    def rank_by_keywords(self, query_text: str, limit: int) -> list[RetrievedChunk]:
        return self._keyword_ranker.rank_chunks(query_text, limit)
