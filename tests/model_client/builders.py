from kant4.model_client.embedding import EmbedderSpec, TransportBackedEmbedder
from kant4.model_client.generation import TransportBackedGenerator
from kant4.model_client.judge import TransportBackedJudge
from kant4.model_client.rerank import TransportBackedReranker
from kant4.model_client.transports import (
    ChatTransport,
    EmbeddingTransport,
    FakeChatTransport,
    FakeEmbeddingTransport,
    FakeRerankTransport,
    RerankTransport,
    build_echo_reply,
    count_whitespace_tokens,
)
from kant4.shared_model.types import ModelRef, ModelRole

TEST_DIMENSION = 16
TEST_MAX_INPUT_TOKENS = 32
TEST_ROOMY_RERANK_INPUT_TOKENS = 128
TEST_TIMEOUT_SECONDS = 12.5
TEST_QUERY_PREFIX = "query: "
TEST_DOCUMENT_PREFIX = "passage: "
TEST_EMBEDDING_MODEL_NAME = "test-embedding"
TEST_RERANK_MODEL_NAME = "test-rerank"


def build_embedder_spec(
    max_input_tokens: int = TEST_MAX_INPUT_TOKENS,
    query_prefix: str = TEST_QUERY_PREFIX,
    document_prefix: str = TEST_DOCUMENT_PREFIX,
) -> EmbedderSpec:
    return EmbedderSpec(
        model_name=TEST_EMBEDDING_MODEL_NAME,
        dimension=TEST_DIMENSION,
        max_input_tokens=max_input_tokens,
        query_prefix=query_prefix,
        document_prefix=document_prefix,
        timeout_seconds=TEST_TIMEOUT_SECONDS,
    )


def build_embedder(
    transport: EmbeddingTransport | None = None, spec: EmbedderSpec | None = None
) -> TransportBackedEmbedder:
    return TransportBackedEmbedder(
        FakeEmbeddingTransport(TEST_DIMENSION) if transport is None else transport,
        build_embedder_spec() if spec is None else spec,
        count_whitespace_tokens,
    )


def build_reranker(
    transport: RerankTransport | None = None,
    max_input_tokens: int = TEST_MAX_INPUT_TOKENS,
) -> TransportBackedReranker:
    return TransportBackedReranker(
        FakeRerankTransport() if transport is None else transport,
        TEST_RERANK_MODEL_NAME,
        max_input_tokens,
        TEST_TIMEOUT_SECONDS,
    )


def build_echo_transport() -> FakeChatTransport:
    return FakeChatTransport(reply_rule=build_echo_reply)


def build_chat_model_ref(role: ModelRole = ModelRole.BASE) -> ModelRef:
    return ModelRef(role=role, model_name="test-chat")


def build_generator(
    transport: ChatTransport | None = None,
) -> TransportBackedGenerator:
    return TransportBackedGenerator(
        build_echo_transport() if transport is None else transport,
        build_chat_model_ref(),
        TEST_TIMEOUT_SECONDS,
    )


def build_judge(transport: ChatTransport | None = None) -> TransportBackedJudge:
    return TransportBackedJudge(
        build_echo_transport() if transport is None else transport,
        build_chat_model_ref(ModelRole.JUDGE),
        TEST_TIMEOUT_SECONDS,
    )
