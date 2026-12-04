from collections.abc import Callable, Sequence
from dataclasses import dataclass
from urllib.parse import quote

from kant4.model_client.embedding.vectors import check_vector_shapes, normalize_vector
from kant4.model_client.transports import (
    EmbeddingRequest,
    EmbeddingTransport,
    translate_transport_errors,
)
from kant4.shared_model.errors import IngestError, InvalidInputError

NO_PREFIX_LABEL = "none"
EMBEDDING_ROLE_LABEL = "임베딩"


@dataclass(frozen=True)
class EmbedderSpec:
    model_name: str
    dimension: int
    max_input_tokens: int
    query_prefix: str
    document_prefix: str
    timeout_seconds: float
    tokenizer_name: str | None = None


def build_prefix_label(prefix: str) -> str:
    return quote(prefix, safe=":") if prefix else NO_PREFIX_LABEL


def build_tokenizer_label(tokenizer_name: str | None) -> str:
    return "" if tokenizer_name is None else f"|tok={quote(tokenizer_name, safe='@')}"


def build_embedder_id(spec: EmbedderSpec) -> str:
    return (
        f"{spec.model_name}"
        f"|prefix={build_prefix_label(spec.query_prefix)}"
        f"/{build_prefix_label(spec.document_prefix)}"
        f"|norm=l2|max={spec.max_input_tokens}|dim={spec.dimension}"
        f"{build_tokenizer_label(spec.tokenizer_name)}"
    )


class TransportBackedEmbedder:
    def __init__(
        self,
        transport: EmbeddingTransport,
        spec: EmbedderSpec,
        count_tokens: Callable[[str], int],
    ) -> None:
        self._transport = transport
        self._spec = spec
        self._count_tokens = count_tokens

    @property
    def embedder_id(self) -> str:
        return build_embedder_id(self._spec)

    @property
    def dimension(self) -> int:
        return self._spec.dimension

    @property
    def max_input_tokens(self) -> int:
        return self._spec.max_input_tokens

    def count_tokens(self, text: str) -> int:
        return self._count_tokens(self._spec.document_prefix + text)

    def embed_chunks(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        self._check_documents_within_limit(texts)
        return self._request_vectors(
            [self._spec.document_prefix + text for text in texts]
        )

    def embed_query(self, text: str) -> list[float]:
        prefixed_text = self._spec.query_prefix + text
        token_count = self._count_tokens(prefixed_text)
        if token_count > self._spec.max_input_tokens:
            raise InvalidInputError(
                f"질문이 임베더 한도를 넘는다 "
                f"({token_count} > {self._spec.max_input_tokens} 토큰)"
            )
        return self._request_vectors([prefixed_text])[0]

    def _check_documents_within_limit(self, texts: Sequence[str]) -> None:
        for index, text in enumerate(texts):
            token_count = self.count_tokens(text)
            if token_count > self._spec.max_input_tokens:
                raise IngestError(
                    f"문서 입력 {index}번이 임베더 한도를 넘는다 "
                    f"({token_count} > {self._spec.max_input_tokens} 토큰)"
                )

    def _request_vectors(self, prefixed_texts: list[str]) -> list[list[float]]:
        request = EmbeddingRequest(
            model_name=self._spec.model_name,
            texts=tuple(prefixed_texts),
            timeout_seconds=self._spec.timeout_seconds,
        )
        with translate_transport_errors(EMBEDDING_ROLE_LABEL):
            reply = self._transport.send_embedding_request(request)
        check_vector_shapes(reply.vectors, len(prefixed_texts), self._spec.dimension)
        return [normalize_vector(vector) for vector in reply.vectors]
