from dataclasses import dataclass
from typing import Literal

from kant4.shared_model.types import ChatMessage

FinishReason = Literal["stop", "length"]


@dataclass(frozen=True)
class ChatRequest:
    model_name: str
    messages: tuple[ChatMessage, ...]
    do_sample: bool
    temperature: float | None
    max_new_tokens: int
    stop_tokens: tuple[str, ...]
    timeout_seconds: float


@dataclass(frozen=True)
class ChatReply:
    text: str
    finish_reason: FinishReason = "stop"
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True)
class EmbeddingRequest:
    model_name: str
    texts: tuple[str, ...]
    timeout_seconds: float


@dataclass(frozen=True)
class EmbeddingReply:
    vectors: list[list[float]]


@dataclass(frozen=True)
class RerankRequest:
    model_name: str
    query: str
    texts: tuple[str, ...]
    timeout_seconds: float


@dataclass(frozen=True)
class RerankReply:
    scores: list[float]
