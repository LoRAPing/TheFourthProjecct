from collections.abc import Sequence

from kant4.rag.retrieval.ranking import build_ranked_chunks
from kant4.shared_model.errors import ModelCallError, RetrievalError
from kant4.shared_model.interfaces import Reranker
from kant4.shared_model.types import RetrievedChunk


class RerankStep:
    def __init__(self, reranker: Reranker) -> None:
        self._reranker = reranker

    def rerank_chunks(
        self, query: str, candidates: Sequence[RetrievedChunk], limit: int
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        candidate_texts = [candidate.chunk.text for candidate in candidates]
        try:
            scores = self._reranker.score_chunks(query, candidate_texts)
        except ModelCallError as error:
            raise RetrievalError(
                "재순위 모델 호출에 실패했다. 재순위 모델 서버 상태를 확인한다"
            ) from error
        if len(scores) != len(candidates):
            raise RetrievalError(
                "재순위 점수 개수가 후보 수와 다르다 "
                f"({len(scores)} != {len(candidates)})"
            )
        return build_ranked_chunks(
            [
                (candidate.chunk, score)
                for candidate, score in zip(candidates, scores, strict=True)
            ],
            limit,
        )
