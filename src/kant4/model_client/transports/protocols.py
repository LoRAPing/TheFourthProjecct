from typing import Protocol, runtime_checkable

from kant4.model_client.transports.types import (
    ChatReply,
    ChatRequest,
    DecisionReply,
    DecisionRequest,
    EmbeddingReply,
    EmbeddingRequest,
    RerankReply,
    RerankRequest,
)


@runtime_checkable
class ChatTransport(Protocol):
    async def send_chat_request(self, request: ChatRequest) -> ChatReply: ...


@runtime_checkable
class EmbeddingTransport(Protocol):
    def send_embedding_request(self, request: EmbeddingRequest) -> EmbeddingReply: ...


@runtime_checkable
class RerankTransport(Protocol):
    def send_rerank_request(self, request: RerankRequest) -> RerankReply: ...


@runtime_checkable
class DecisionTransport(Protocol):
    async def send_decision_request(
        self, request: DecisionRequest
    ) -> DecisionReply: ...
