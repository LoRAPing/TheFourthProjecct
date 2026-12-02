from collections.abc import Sequence

from kant4.model_client.transports import (
    RerankRequest,
    RerankTransport,
    translate_transport_errors,
)
from kant4.shared_model.errors import ModelCallError

RERANK_ROLE_LABEL = "재순위"


class TransportBackedReranker:
    def __init__(
        self,
        transport: RerankTransport,
        model_name: str,
        max_input_tokens: int,
        timeout_seconds: float,
    ) -> None:
        self._transport = transport
        self._model_name = model_name
        self._max_input_tokens = max_input_tokens
        self._timeout_seconds = timeout_seconds

    @property
    def reranker_id(self) -> str:
        return f"{self._model_name}|max={self._max_input_tokens}"

    @property
    def max_input_tokens(self) -> int:
        return self._max_input_tokens

    def score_chunks(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        request = RerankRequest(
            model_name=self._model_name,
            query=query,
            texts=tuple(texts),
            timeout_seconds=self._timeout_seconds,
        )
        with translate_transport_errors(RERANK_ROLE_LABEL):
            reply = self._transport.send_rerank_request(request)
        if len(reply.scores) != len(texts):
            raise ModelCallError(
                f"재순위 응답 개수가 요청과 다르다 "
                f"({len(reply.scores)} != {len(texts)})"
            )
        return [float(score) for score in reply.scores]
