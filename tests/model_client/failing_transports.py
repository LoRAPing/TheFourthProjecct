from kant4.model_client.transports import (
    ChatReply,
    ChatRequest,
    EmbeddingReply,
    EmbeddingRequest,
    RerankReply,
    RerankRequest,
)

LEAKY_FAILURE_MESSAGE = "connect failed: https://host.invalid/v1?api_key=leaky-value"


class TimeoutEmbeddingTransport:
    def send_embedding_request(self, request: EmbeddingRequest) -> EmbeddingReply:
        raise TimeoutError(LEAKY_FAILURE_MESSAGE)


class ConnectionFailureEmbeddingTransport:
    def send_embedding_request(self, request: EmbeddingRequest) -> EmbeddingReply:
        raise ConnectionError(LEAKY_FAILURE_MESSAGE)


class TimeoutRerankTransport:
    def send_rerank_request(self, request: RerankRequest) -> RerankReply:
        raise TimeoutError(LEAKY_FAILURE_MESSAGE)


class ConnectionFailureRerankTransport:
    def send_rerank_request(self, request: RerankRequest) -> RerankReply:
        raise ConnectionError(LEAKY_FAILURE_MESSAGE)


class TimeoutChatTransport:
    async def send_chat_request(self, request: ChatRequest) -> ChatReply:
        raise TimeoutError(LEAKY_FAILURE_MESSAGE)


class ConnectionFailureChatTransport:
    async def send_chat_request(self, request: ChatRequest) -> ChatReply:
        raise ConnectionError(LEAKY_FAILURE_MESSAGE)
