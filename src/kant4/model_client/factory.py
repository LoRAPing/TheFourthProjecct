from collections.abc import Callable
from typing import NoReturn

from pydantic import SecretStr

from kant4.model_client.decision import TransportBackedYesNoDecider
from kant4.model_client.embedding import EmbedderSpec, TransportBackedEmbedder
from kant4.model_client.generation import TransportBackedGenerator
from kant4.model_client.judge import TransportBackedJudge
from kant4.model_client.rerank import TransportBackedReranker
from kant4.model_client.token_counting import (
    load_token_counter,
    load_tokenizer_file_label,
)
from kant4.model_client.transports import (
    ChatTransport,
    DecisionTransport,
    EmbeddingTransport,
    FakeChatTransport,
    FakeDecisionTransport,
    FakeEmbeddingTransport,
    FakeRerankTransport,
    HttpChatTransport,
    HttpDecisionTransport,
    HttpEmbeddingTransport,
    LocalRerankTransport,
    RerankTransport,
    build_echo_reply,
    build_openai_chat_body,
    count_whitespace_tokens,
)
from kant4.shared_model.errors import InvalidInputError
from kant4.shared_model.interfaces import (
    Embedder,
    Generator,
    Judge,
    Reranker,
    YesNoDecider,
)
from kant4.shared_model.types import ModelRef, ModelRole
from kant4.util import (
    ChatModelSettings,
    DecisionSettings,
    EmbeddingSettings,
    RerankSettings,
    Settings,
    TransportKind,
)

CHAT_VARIABLE_PREFIXES = {
    ModelRole.BASE: "GENERATION_BASE",
    ModelRole.TUNED: "GENERATION_TUNED",
    ModelRole.JUDGE: "JUDGE",
}


def raise_unimplemented_transport(kind: TransportKind, role_label: str) -> NoReturn:
    raise InvalidInputError(f"미구현 전달 방식: {kind.value} (역할: {role_label})")


def create_http_embedding_transport(
    settings: EmbeddingSettings,
) -> HttpEmbeddingTransport:
    endpoint = settings.endpoint
    if endpoint.base_url is None:
        raise InvalidInputError("EMBEDDING_BASE_URL 값이 필요하다")
    if endpoint.api_token is None:
        raise InvalidInputError("EMBEDDING_API_TOKEN 값이 필요하다")
    return HttpEmbeddingTransport(
        base_url=endpoint.base_url,
        api_token=endpoint.api_token,
        dimension=settings.dimension,
    )


def create_embedding_transport(settings: EmbeddingSettings) -> EmbeddingTransport:
    if settings.endpoint.transport is TransportKind.FAKE:
        return FakeEmbeddingTransport(dimension=settings.dimension)
    if settings.endpoint.transport is TransportKind.HTTP:
        return create_http_embedding_transport(settings)
    raise_unimplemented_transport(settings.endpoint.transport, "embedding")


def create_rerank_transport(settings: RerankSettings) -> RerankTransport:
    if settings.endpoint.transport is TransportKind.FAKE:
        return FakeRerankTransport()
    if settings.endpoint.transport is TransportKind.LOCAL:
        return LocalRerankTransport(max_input_tokens=settings.max_input_tokens)
    raise_unimplemented_transport(settings.endpoint.transport, "rerank")


def require_chat_endpoint_credentials(
    settings: ChatModelSettings, role: ModelRole
) -> tuple[str, SecretStr]:
    endpoint = settings.endpoint
    variable_prefix = CHAT_VARIABLE_PREFIXES[role]
    if endpoint.base_url is None:
        raise InvalidInputError(f"{variable_prefix}_BASE_URL 값이 필요하다")
    if endpoint.api_token is None:
        raise InvalidInputError(f"{variable_prefix}_API_TOKEN 값이 필요하다")
    return endpoint.base_url, endpoint.api_token


def create_http_chat_transport(
    settings: ChatModelSettings, role: ModelRole
) -> HttpChatTransport:
    base_url, api_token = require_chat_endpoint_credentials(settings, role)
    return HttpChatTransport(base_url=base_url, api_token=api_token)


def create_openai_chat_transport(
    settings: ChatModelSettings, role: ModelRole
) -> HttpChatTransport:
    base_url, api_token = require_chat_endpoint_credentials(settings, role)
    return HttpChatTransport(
        base_url=base_url, api_token=api_token, build_body=build_openai_chat_body
    )


def create_chat_transport(
    settings: ChatModelSettings, role: ModelRole
) -> ChatTransport:
    if settings.endpoint.transport is TransportKind.FAKE:
        return FakeChatTransport(reply_rule=build_echo_reply)
    if settings.endpoint.transport is TransportKind.HTTP:
        return create_http_chat_transport(settings, role)
    if settings.endpoint.transport is TransportKind.OPENAI:
        return create_openai_chat_transport(settings, role)
    raise_unimplemented_transport(settings.endpoint.transport, role.value)


def build_model_ref(settings: ChatModelSettings, role: ModelRole) -> ModelRef:
    return ModelRef(
        role=role,
        model_name=settings.endpoint.model_name,
        base_model_id=settings.base_model_id,
        adapter_commit_sha=settings.adapter_commit_sha,
    )


def create_embedding_token_counter(
    settings: EmbeddingSettings,
) -> Callable[[str], int]:
    if settings.tokenizer_file is not None:
        return load_token_counter(settings.tokenizer_file, add_special_tokens=True)
    if settings.endpoint.transport is TransportKind.FAKE:
        return count_whitespace_tokens
    raise InvalidInputError("EMBEDDING_TOKENIZER_FILE 값이 필요하다")


def name_embedding_tokenizer(settings: EmbeddingSettings) -> str | None:
    if settings.tokenizer_file is None:
        return None
    return load_tokenizer_file_label(settings.tokenizer_file)


def create_embedder(settings: Settings) -> Embedder:
    embedding = settings.embedding
    transport = create_embedding_transport(embedding)
    token_counter = create_embedding_token_counter(embedding)
    spec = EmbedderSpec(
        model_name=embedding.endpoint.model_name,
        dimension=embedding.dimension,
        max_input_tokens=embedding.max_input_tokens,
        query_prefix=embedding.query_prefix,
        document_prefix=embedding.document_prefix,
        timeout_seconds=embedding.endpoint.timeout_seconds,
        tokenizer_name=name_embedding_tokenizer(embedding),
    )
    return TransportBackedEmbedder(transport, spec, token_counter)


def create_reranker(settings: Settings) -> Reranker:
    rerank = settings.rerank
    return TransportBackedReranker(
        create_rerank_transport(rerank),
        rerank.endpoint.model_name,
        rerank.max_input_tokens,
        rerank.endpoint.timeout_seconds,
    )


def select_generation_settings(
    settings: Settings, role: ModelRole
) -> ChatModelSettings:
    if role is ModelRole.BASE:
        return settings.generation.base
    if role is ModelRole.TUNED:
        return settings.generation.tuned
    raise InvalidInputError(
        f"생성 모델 역할은 base 또는 tuned 여야 한다 (받은 값: {role.value})"
    )


def create_generator(settings: Settings, role: ModelRole) -> Generator:
    generation_settings = select_generation_settings(settings, role)
    return TransportBackedGenerator(
        create_chat_transport(generation_settings, role),
        build_model_ref(generation_settings, role),
        generation_settings.endpoint.timeout_seconds,
    )


def create_judge(settings: Settings) -> Judge:
    return TransportBackedJudge(
        create_chat_transport(settings.judge, ModelRole.JUDGE),
        build_model_ref(settings.judge, ModelRole.JUDGE),
        settings.judge.endpoint.timeout_seconds,
    )


def create_http_decision_transport(settings: DecisionSettings) -> HttpDecisionTransport:
    endpoint = settings.endpoint
    if endpoint.base_url is None:
        raise InvalidInputError("DECISION_BASE_URL 값이 필요하다")
    if endpoint.api_token is None:
        raise InvalidInputError("DECISION_API_TOKEN 값이 필요하다")
    return HttpDecisionTransport(
        decisions_url=endpoint.base_url, api_token=endpoint.api_token
    )


def create_decision_transport(settings: DecisionSettings) -> DecisionTransport:
    if settings.endpoint.transport is TransportKind.FAKE:
        return FakeDecisionTransport()
    if settings.endpoint.transport is TransportKind.HTTP:
        return create_http_decision_transport(settings)
    raise_unimplemented_transport(settings.endpoint.transport, "decision")


def create_yes_no_decider(settings: Settings) -> YesNoDecider:
    decision = settings.decision
    return TransportBackedYesNoDecider(
        create_decision_transport(decision),
        decision.endpoint.model_name,
        decision.endpoint.timeout_seconds,
    )
