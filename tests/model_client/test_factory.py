import pytest
from pydantic import SecretStr

from kant4.model_client import factory
from kant4.model_client.factory import (
    create_chat_transport,
    create_embedder,
    create_embedding_transport,
    create_generator,
    create_judge,
    create_rerank_transport,
    create_reranker,
)
from kant4.model_client.transports import (
    ChatTransport,
    EmbeddingTransport,
    FakeChatTransport,
    FakeEmbeddingTransport,
    FakeRerankTransport,
    HttpChatTransport,
    HttpEmbeddingTransport,
    LocalRerankTransport,
    RerankTransport,
    build_echo_reply,
)
from kant4.shared_model.errors import InvalidInputError
from kant4.shared_model.types import ModelRole
from kant4.util import (
    ChatModelSettings,
    EmbeddingSettings,
    GenerationSettings,
    ModelEndpointSettings,
    RerankSettings,
    Settings,
    TransportKind,
)
from tests.model_client.conformance import (
    assert_embedder_conforms,
    assert_generator_conforms,
    assert_judge_conforms,
    assert_reranker_conforms,
)
from tests.shared_model.factories import build_gen_config, build_model_input

UNIMPLEMENTED_CHAT_KINDS = [TransportKind.LOCAL]
CUSTOM_TIMEOUT_SECONDS = 3.5
CUSTOM_DIMENSION = 8
CUSTOM_MAX_INPUT_TOKENS = 40
BASE_MODEL_ID = "Qwen/Qwen3-14B"
ADAPTER_COMMIT_SHA = "abc1234"


def build_endpoint(
    model_name: str, transport: TransportKind = TransportKind.FAKE
) -> ModelEndpointSettings:
    return ModelEndpointSettings(
        transport=transport,
        model_name=model_name,
        timeout_seconds=CUSTOM_TIMEOUT_SECONDS,
    )


def build_chat_settings(
    model_name: str, transport: TransportKind = TransportKind.FAKE
) -> ChatModelSettings:
    return ChatModelSettings(endpoint=build_endpoint(model_name, transport))


def build_embedding_settings(
    transport: TransportKind = TransportKind.FAKE,
) -> EmbeddingSettings:
    return EmbeddingSettings(
        endpoint=build_endpoint("custom-embedding", transport),
        dimension=CUSTOM_DIMENSION,
        max_input_tokens=CUSTOM_MAX_INPUT_TOKENS,
        query_prefix="q: ",
        document_prefix="d: ",
    )


def build_rerank_settings(
    transport: TransportKind = TransportKind.FAKE,
) -> RerankSettings:
    return RerankSettings(
        endpoint=build_endpoint("custom-rerank", transport),
        max_input_tokens=CUSTOM_MAX_INPUT_TOKENS,
    )


def test_create_embedder_builds_embedder_conforming_to_contract() -> None:
    assert_embedder_conforms(create_embedder(Settings()))


def test_create_embedder_applies_embedding_settings() -> None:
    embedder = create_embedder(Settings(embedding=build_embedding_settings()))
    assert embedder.dimension == CUSTOM_DIMENSION
    assert embedder.max_input_tokens == CUSTOM_MAX_INPUT_TOKENS
    assert embedder.embedder_id == (
        f"custom-embedding|prefix=q:%20/d:%20|norm=l2"
        f"|max={CUSTOM_MAX_INPUT_TOKENS}|dim={CUSTOM_DIMENSION}"
    )
    assert len(embedder.embed_query("질문")) == CUSTOM_DIMENSION


def test_create_embedder_passes_endpoint_timeout_to_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_transport = FakeEmbeddingTransport(CUSTOM_DIMENSION)

    def return_recording_transport(settings: EmbeddingSettings) -> EmbeddingTransport:
        return recording_transport

    monkeypatch.setattr(
        factory, "create_embedding_transport", return_recording_transport
    )
    create_embedder(Settings(embedding=build_embedding_settings())).embed_query("질문")
    assert recording_transport.received_requests[0].timeout_seconds == (
        CUSTOM_TIMEOUT_SECONDS
    )


def test_create_reranker_builds_reranker_conforming_to_contract() -> None:
    assert_reranker_conforms(create_reranker(Settings()))


def test_create_reranker_applies_rerank_settings() -> None:
    reranker = create_reranker(Settings(rerank=build_rerank_settings()))
    assert reranker.reranker_id == f"custom-rerank|max={CUSTOM_MAX_INPUT_TOKENS}"


def test_create_reranker_passes_endpoint_timeout_to_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_transport = FakeRerankTransport()

    def return_recording_transport(settings: RerankSettings) -> RerankTransport:
        return recording_transport

    monkeypatch.setattr(factory, "create_rerank_transport", return_recording_transport)
    create_reranker(Settings(rerank=build_rerank_settings())).score_chunks(
        "질문", ["본문"]
    )
    assert recording_transport.received_requests[0].timeout_seconds == (
        CUSTOM_TIMEOUT_SECONDS
    )


@pytest.mark.parametrize("role", [ModelRole.BASE, ModelRole.TUNED])
async def test_create_generator_builds_generator_conforming_to_contract(
    role: ModelRole,
) -> None:
    await assert_generator_conforms(create_generator(Settings(), role))


def test_create_generator_selects_settings_by_role() -> None:
    settings = Settings(
        generation=GenerationSettings(
            base=build_chat_settings("base-model"),
            tuned=ChatModelSettings(
                endpoint=build_endpoint("tuned-model"),
                base_model_id=BASE_MODEL_ID,
                adapter_commit_sha=ADAPTER_COMMIT_SHA,
            ),
        )
    )
    base_ref = create_generator(settings, ModelRole.BASE).model_ref
    tuned_ref = create_generator(settings, ModelRole.TUNED).model_ref
    assert (base_ref.role, base_ref.model_name) == (ModelRole.BASE, "base-model")
    assert base_ref.adapter_commit_sha is None
    assert (tuned_ref.role, tuned_ref.model_name) == (ModelRole.TUNED, "tuned-model")
    assert tuned_ref.base_model_id == BASE_MODEL_ID
    assert tuned_ref.adapter_commit_sha == ADAPTER_COMMIT_SHA


def test_create_generator_rejects_judge_role() -> None:
    with pytest.raises(InvalidInputError, match="judge"):
        create_generator(Settings(), ModelRole.JUDGE)


async def test_create_generator_passes_endpoint_timeout_to_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_transport = FakeChatTransport(reply_rule=build_echo_reply)

    def return_recording_transport(
        settings: ChatModelSettings, role: ModelRole
    ) -> ChatTransport:
        return recording_transport

    monkeypatch.setattr(factory, "create_chat_transport", return_recording_transport)
    settings = Settings(
        generation=GenerationSettings(base=build_chat_settings("base-model"))
    )
    await create_generator(settings, ModelRole.BASE).generate_response(
        build_model_input(), build_gen_config()
    )
    assert recording_transport.received_requests[0].timeout_seconds == (
        CUSTOM_TIMEOUT_SECONDS
    )


async def test_create_judge_builds_judge_conforming_to_contract() -> None:
    await assert_judge_conforms(create_judge(Settings()))


def test_create_judge_uses_judge_settings_and_role() -> None:
    judge = create_judge(Settings(judge=build_chat_settings("judge-model")))
    assert judge.model_ref.role is ModelRole.JUDGE
    assert judge.model_ref.model_name == "judge-model"


async def test_create_judge_passes_endpoint_timeout_to_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording_transport = FakeChatTransport(reply_rule=build_echo_reply)

    def return_recording_transport(
        settings: ChatModelSettings, role: ModelRole
    ) -> ChatTransport:
        return recording_transport

    monkeypatch.setattr(factory, "create_chat_transport", return_recording_transport)
    judge = create_judge(Settings(judge=build_chat_settings("judge-model")))
    await judge.request_judgement(build_model_input(), build_gen_config())
    assert recording_transport.received_requests[0].timeout_seconds == (
        CUSTOM_TIMEOUT_SECONDS
    )


def test_create_transports_build_fake_transports_for_fake_kind() -> None:
    assert isinstance(
        create_embedding_transport(build_embedding_settings()), EmbeddingTransport
    )
    assert isinstance(create_rerank_transport(build_rerank_settings()), RerankTransport)
    assert isinstance(
        create_chat_transport(build_chat_settings("m"), ModelRole.BASE), ChatTransport
    )


def test_create_embedder_rejects_unimplemented_local_transport() -> None:
    settings = Settings(embedding=build_embedding_settings(TransportKind.LOCAL))
    with pytest.raises(InvalidInputError, match="미구현 전달 방식"):
        create_embedder(settings)


def build_http_embedding_settings(
    base_url: str | None, api_token: SecretStr | None
) -> EmbeddingSettings:
    return EmbeddingSettings(
        endpoint=ModelEndpointSettings(
            transport=TransportKind.HTTP,
            base_url=base_url,
            model_name="text-embedding-3-small",
            api_token=api_token,
        ),
        dimension=CUSTOM_DIMENSION,
    )


def test_create_embedding_transport_builds_http_transport() -> None:
    settings = build_http_embedding_settings(
        "https://models.invalid/v1", SecretStr("sample-value")
    )
    transport = create_embedding_transport(settings)
    assert isinstance(transport, HttpEmbeddingTransport)


@pytest.mark.parametrize(
    ("base_url", "api_token", "missing_name"),
    [
        (None, SecretStr("sample-value"), "EMBEDDING_BASE_URL"),
        ("https://models.invalid/v1", None, "EMBEDDING_API_TOKEN"),
    ],
)
def test_create_embedding_transport_rejects_http_without_required_setting(
    base_url: str | None, api_token: SecretStr | None, missing_name: str
) -> None:
    settings = build_http_embedding_settings(base_url, api_token)
    with pytest.raises(InvalidInputError, match=missing_name):
        create_embedding_transport(settings)


def test_create_reranker_rejects_unimplemented_http_transport() -> None:
    settings = Settings(rerank=build_rerank_settings(TransportKind.HTTP))
    with pytest.raises(InvalidInputError, match="미구현 전달 방식"):
        create_reranker(settings)


def test_create_rerank_transport_builds_local_transport_for_local_kind() -> None:
    transport = create_rerank_transport(build_rerank_settings(TransportKind.LOCAL))
    assert isinstance(transport, LocalRerankTransport)


@pytest.mark.parametrize("kind", UNIMPLEMENTED_CHAT_KINDS)
@pytest.mark.parametrize("role", [ModelRole.BASE, ModelRole.TUNED])
def test_create_generator_rejects_unimplemented_transport(
    kind: TransportKind, role: ModelRole
) -> None:
    generation = GenerationSettings(
        base=build_chat_settings("base-model", kind),
        tuned=build_chat_settings("tuned-model", kind),
    )
    with pytest.raises(InvalidInputError, match="미구현 전달 방식"):
        create_generator(Settings(generation=generation), role)


@pytest.mark.parametrize("kind", UNIMPLEMENTED_CHAT_KINDS)
def test_create_judge_rejects_unimplemented_transport(kind: TransportKind) -> None:
    settings = Settings(judge=build_chat_settings("judge-model", kind))
    with pytest.raises(InvalidInputError, match="미구현 전달 방식"):
        create_judge(settings)


def test_unimplemented_transport_error_names_kind_without_endpoint_details() -> None:
    endpoint = ModelEndpointSettings(
        transport=TransportKind.LOCAL,
        base_url="https://models.invalid/v1",
        model_name="m",
    )
    settings = Settings(judge=ChatModelSettings(endpoint=endpoint))
    with pytest.raises(InvalidInputError) as raised:
        create_judge(settings)
    assert "local" in raised.value.message
    assert "models.invalid" not in raised.value.message


def build_http_chat_settings(
    base_url: str | None, api_token: SecretStr | None
) -> ChatModelSettings:
    return ChatModelSettings(
        endpoint=ModelEndpointSettings(
            transport=TransportKind.HTTP,
            base_url=base_url,
            model_name="served-model",
            api_token=api_token,
        )
    )


@pytest.mark.parametrize("role", list(ModelRole))
def test_create_chat_transport_builds_http_transport(role: ModelRole) -> None:
    settings = build_http_chat_settings(
        "https://models.endpoints.huggingface.cloud", SecretStr("sample-value")
    )
    assert isinstance(create_chat_transport(settings, role), HttpChatTransport)


@pytest.mark.parametrize(
    ("role", "base_url", "api_token", "missing_name"),
    [
        (ModelRole.BASE, None, SecretStr("v"), "GENERATION_BASE_BASE_URL"),
        (ModelRole.TUNED, "https://models.invalid", None, "GENERATION_TUNED_API_TOKEN"),
        (ModelRole.JUDGE, None, SecretStr("v"), "JUDGE_BASE_URL"),
        (ModelRole.JUDGE, "https://models.invalid", None, "JUDGE_API_TOKEN"),
    ],
)
def test_create_chat_transport_rejects_http_without_required_setting(
    role: ModelRole,
    base_url: str | None,
    api_token: SecretStr | None,
    missing_name: str,
) -> None:
    settings = build_http_chat_settings(base_url, api_token)
    with pytest.raises(InvalidInputError, match=missing_name):
        create_chat_transport(settings, role)
