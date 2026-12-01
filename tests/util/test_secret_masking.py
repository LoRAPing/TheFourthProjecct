import pytest
from pydantic import SecretStr

from kant4.util import (
    ChatModelSettings,
    EmbeddingSettings,
    GenerationSettings,
    ModelEndpointSettings,
    ObservabilitySettings,
    RerankSettings,
    Settings,
    mask_secret_values,
)
from kant4.util.secret_masking import collect_secret_values, mask_known_secret_values

ENDPOINT_VALUES = [
    "embedding-credential",
    "rerank-credential",
    "base-credential",
    "tuned-credential",
    "judge-credential",
]
OBSERVABILITY_VALUES = ["public-credential", "private-credential"]


def build_endpoint_with_token(token_value: str) -> ModelEndpointSettings:
    return ModelEndpointSettings(model_name="model", api_token=SecretStr(token_value))


def build_settings_with_every_secret() -> Settings:
    embedding_token, rerank_token, base_token, tuned_token, judge_token = (
        ENDPOINT_VALUES
    )
    public_value, private_value = OBSERVABILITY_VALUES
    return Settings(
        embedding=EmbeddingSettings(
            endpoint=build_endpoint_with_token(embedding_token)
        ),
        rerank=RerankSettings(endpoint=build_endpoint_with_token(rerank_token)),
        generation=GenerationSettings(
            base=ChatModelSettings(endpoint=build_endpoint_with_token(base_token)),
            tuned=ChatModelSettings(endpoint=build_endpoint_with_token(tuned_token)),
        ),
        judge=ChatModelSettings(endpoint=build_endpoint_with_token(judge_token)),
        observability=ObservabilitySettings(
            enabled=True,
            public_key=SecretStr(public_value),
            secret_key=SecretStr(private_value),
            host="https://trace.invalid",
        ),
    )


@pytest.mark.parametrize(
    ("text", "expected_text"),
    [
        ("Authorization: Bearer abc.def-123", "Authorization: Bearer ***"),
        ("api_key=abcdef123 timeout=5", "api_key=*** timeout=5"),
        ("EMBEDDING_API_TOKEN=xyz987", "EMBEDDING_API_TOKEN=***"),
        ("LANGFUSE_SECRET_KEY: abcd1234", "LANGFUSE_SECRET_KEY: ***"),
        ('{"secret_key": "abcd1234", "n": 1}', '{"secret_key": "***", "n": 1}'),
        ("password='hunter22'", "password='***'"),
        ("https://user:pass@host.invalid/path", "https://***@host.invalid/path"),
        ("token hf_abcdefghijkl used", "token *** used"),
        ("key pk-lf-abcdef1234 end", "key *** end"),
    ],
)
def test_mask_secret_values_hides_credential_shaped_text(
    text: str, expected_text: str
) -> None:
    assert mask_secret_values(text) == expected_text


@pytest.mark.parametrize(
    "text",
    [
        "모델 호출 실패: 시간 초과 (timeout=30)",
        "max_new_tokens=256 input_tokens=11",
        "token_count: 5",
        "https://host.invalid/path",
        "",
    ],
)
def test_mask_secret_values_keeps_ordinary_text(text: str) -> None:
    assert mask_secret_values(text) == text


def test_mask_secret_values_is_idempotent() -> None:
    once = mask_secret_values("api_key=abcdef123 Bearer abc.def")
    assert mask_secret_values(once) == once


def test_mask_known_secret_values_replaces_each_known_value() -> None:
    masked_text = mask_known_secret_values(
        "first-credential and second-credential",
        ["first-credential", "second-credential"],
    )
    assert masked_text == "*** and ***"


def test_mask_known_secret_values_replaces_longer_value_first() -> None:
    masked_text = mask_known_secret_values(
        "long-credential-value", ["long-credential", "long-credential-value"]
    )
    assert masked_text == "***"


def test_mask_known_secret_values_skips_too_short_values() -> None:
    assert mask_known_secret_values("a b c", ["a", ""]) == "a b c"


def test_collect_secret_values_gathers_every_token_and_key() -> None:
    collected_values = collect_secret_values(build_settings_with_every_secret())
    assert sorted(collected_values) == sorted(ENDPOINT_VALUES + OBSERVABILITY_VALUES)


def test_collect_secret_values_returns_nothing_for_default_settings() -> None:
    assert collect_secret_values(Settings()) == ()
