from collections.abc import Callable, Sequence

from kant4.rag.retrieval.ranking import build_ranked_chunks
from kant4.shared_model.errors import ModelCallError, RetrievalError
from kant4.shared_model.interfaces import Reranker
from kant4.shared_model.types import RetrievedChunk


class RerankStep:
    def __init__(self, reranker: Reranker, count_tokens: Callable[[str], int]) -> None:
        self._reranker = reranker
        self._count_tokens = count_tokens

    def _check_inputs_within_limit(
        self, query: str, candidates: Sequence[RetrievedChunk]
    ) -> None:
        query_token_count = self._count_tokens(query)
        limit = self._reranker.max_input_tokens
        for position, candidate in enumerate(candidates, start=1):
            input_token_count = query_token_count + self._count_tokens(
                candidate.chunk.text
            )
            if input_token_count > limit:
                raise RetrievalError(
                    f"재순위 입력이 한도를 넘는다: {position}번째 후보 "
                    f"(질문 {query_token_count} + 청크 "
                    f"{input_token_count - query_token_count} = "
                    f"{input_token_count} 토큰 > 한도 {limit}). "
                    "재순위 입력 한도나 청크 한도 설정을 맞춘다"
                )

    def rerank_chunks(
        self, query: str, candidates: Sequence[RetrievedChunk], limit: int
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        self._check_inputs_within_limit(query, candidates)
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
