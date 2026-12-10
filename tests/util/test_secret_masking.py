import time

import pytest
from pydantic import SecretStr

from kant4.util import (
    ChatModelSettings,
    EmbeddingSettings,
    GenerationSettings,
    ModelEndpointSettings,
    ObservabilitySettings,
    RerankSettings,
    SessionSettings,
    SessionStoreKind,
    Settings,
    mask_secret_values,
)
from kant4.util.secret_masking import (
    collect_secret_values,
    mask_email_addresses,
    mask_known_secret_values,
)

ENDPOINT_VALUES = [
    "embedding-credential",
    "rerank-credential",
    "base-credential",
    "tuned-credential",
    "judge-credential",
]
OBSERVABILITY_VALUES = ["public-credential", "private-credential"]
DATABASE_CREDENTIAL = "p@ss/word"
ENCODED_CREDENTIAL = "p%40ss%2Fword"
DATABASE_URL_TEMPLATE = "postgresql://kant4:{credential}@postgres:5432/kant4"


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


def build_settings_with_database_url(database_url: str) -> Settings:
    return Settings(
        session=SessionSettings(
            store=SessionStoreKind.POSTGRES, database_url=SecretStr(database_url)
        )
    )


def test_collect_secret_values_includes_the_database_address_and_its_password() -> None:
    database_url = DATABASE_URL_TEMPLATE.format(credential=ENCODED_CREDENTIAL)
    collected_values = collect_secret_values(
        build_settings_with_database_url(database_url)
    )
    assert database_url in collected_values
    assert ENCODED_CREDENTIAL in collected_values
    assert DATABASE_CREDENTIAL in collected_values


def test_collect_secret_values_lists_a_plain_password_once() -> None:
    database_url = DATABASE_URL_TEMPLATE.format(credential="plain-credential")
    collected_values = collect_secret_values(
        build_settings_with_database_url(database_url)
    )
    assert sorted(collected_values) == sorted([database_url, "plain-credential"])


def test_collect_secret_values_keeps_the_whole_address_when_it_has_no_password() -> (
    None
):
    database_url = "postgresql://kant4@postgres:5432/kant4"
    collected_values = collect_secret_values(
        build_settings_with_database_url(database_url)
    )
    assert collected_values == (database_url,)


def test_collect_secret_values_survives_an_address_the_url_parser_rejects() -> None:
    database_url = "postgresql://kant4:secret-value@[broken/kant4"
    collected_values = collect_secret_values(
        build_settings_with_database_url(database_url)
    )
    assert collected_values == (database_url,)


def test_database_password_is_masked_in_text_once_collected() -> None:
    database_url = DATABASE_URL_TEMPLATE.format(credential=ENCODED_CREDENTIAL)
    secret_values = collect_secret_values(
        build_settings_with_database_url(database_url)
    )
    masked_text = mask_known_secret_values(
        f"connection to {DATABASE_CREDENTIAL} and {ENCODED_CREDENTIAL} failed",
        secret_values,
    )
    assert DATABASE_CREDENTIAL not in masked_text
    assert ENCODED_CREDENTIAL not in masked_text


def test_mask_email_addresses_replaces_every_address() -> None:
    masked_text = mask_email_addresses("a.b+c@example.co.kr 와 d@e.com 에게")
    assert masked_text == "[EMAIL] 와 [EMAIL] 에게"


def test_mask_email_addresses_keeps_text_without_address() -> None:
    assert mask_email_addresses("주식 소각 @ 3월 a@b") == "주식 소각 @ 3월 a@b"


LONG_TEXT_MASKING_SECONDS_LIMIT = 2


def test_mask_email_addresses_handles_a_very_long_run_without_address_quickly() -> None:
    started_at = time.perf_counter()
    masked_text = mask_email_addresses("a." * 100_000)
    assert masked_text == "a." * 100_000
    assert time.perf_counter() - started_at < LONG_TEXT_MASKING_SECONDS_LIMIT
