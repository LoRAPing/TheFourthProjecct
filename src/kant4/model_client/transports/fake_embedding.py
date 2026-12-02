import hashlib
import math

from kant4.model_client.transports.types import EmbeddingReply, EmbeddingRequest
from kant4.shared_model.errors import InvalidInputError

WORD_HASH_BYTE_COUNT = 4


def calculate_word_index(word: str, dimension: int) -> int:
    digest = hashlib.sha256(word.encode("utf-8")).digest()
    return int.from_bytes(digest[:WORD_HASH_BYTE_COUNT], "big") % dimension


def build_hashed_vector(text: str, dimension: int) -> list[float]:
    vector = [0.0] * dimension
    for word in text.lower().split() or [text]:
        vector[calculate_word_index(word, dimension)] += 1.0
    length = math.sqrt(math.fsum(value * value for value in vector))
    return [value / length for value in vector]


class FakeEmbeddingTransport:
    def __init__(self, dimension: int) -> None:
        if dimension < 1:
            raise InvalidInputError("가짜 임베딩 차원은 1 이상이어야 한다")
        self._dimension = dimension
        self.received_requests: list[EmbeddingRequest] = []

    def send_embedding_request(self, request: EmbeddingRequest) -> EmbeddingReply:
        self.received_requests.append(request)
        return EmbeddingReply(
            vectors=[
                build_hashed_vector(text, self._dimension) for text in request.texts
            ]
        )
