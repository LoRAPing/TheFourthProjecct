from collections.abc import Iterator, Mapping
from pathlib import Path

import pytest

from kant4.util import (
    IndexSettings,
    IndexStoreKind,
    LogLevel,
    RetrievalModeSetting,
    SessionSettings,
    SessionStoreKind,
    Settings,
    SettingsError,
    TransportKind,
    load_evaluation_settings,
    load_settings,
)

ENV_EXAMPLE_PATH = Path(__file__).resolve().parents[2] / ".env.example"
SAMPLE_PORT = 9001
SAMPLE_DIMENSION = 128
SAMPLE_RETRIEVAL_COUNT = 8
SAMPLE_TIMEOUT_SECONDS = 12.5
SAMPLE_THRESHOLD = 0.35
SAMPLE_MAX_INPUT_TOKENS = 4096
SAMPLE_RESERVED_OUTPUT_TOKENS = 512
SAMPLE_URL = "https://models.invalid/v1"
SAMPLE_QDRANT_URL = "http://qdrant:6333"
SAMPLE_WAIT_SECONDS = 30
SAMPLE_POOL_MAX = 6
SAMPLE_DATABASE_URL = "postgresql://kant4:sample-credential-value@postgres:5432/kant4"
SAMPLE_CREDENTIAL = "sample-credential-value"
SAMPLE_KEY_NAME_PAIR = ("sample-public-value", "sample-private-value")
NON_LOADER_VARIABLE_NAMES = frozenset(
    {
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
        "POSTGRES_DB",
        "QDRANT_HTTP_PORT",
        "QDRANT_GRPC_PORT",
        "REDIS_PORT",
        "POSTGRES_PORT",
        "HF_CACHE_DIR",
        "OPENAI_API_KEY",
        "RAGAS_DO_NOT_TRACK",
    }
)


class RecordingEnvironment(Mapping[str, str]):
    def __init__(self, values: Mapping[str, str]) -> None:
        self._values = dict(values)
        self.requested_names: set[str] = set()

    def __getitem__(self, key: str) -> str:
        self.requested_names.add(key)
        return self._values[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)


def read_env_example_entries() -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in ENV_EXAMPLE_PATH.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            name, value = line.split("=", maxsplit=1)
            entries[name] = value
    return entries


def read_names_the_loader_requests() -> set[str]:
    environment = RecordingEnvironment({})
    load_settings(environment)
    load_evaluation_settings(environment)
    return environment.requested_names


def test_load_settings_without_variables_returns_default_settings() -> None:
    assert load_settings({}) == Settings()


def test_load_settings_defaults_use_fake_transport_for_every_role() -> None:
    settings = load_settings({})
    assert settings.embedding.endpoint.transport is TransportKind.FAKE
    assert settings.rerank.endpoint.transport is TransportKind.FAKE
    assert settings.generation.base.endpoint.transport is TransportKind.FAKE
    assert settings.generation.tuned.endpoint.transport is TransportKind.FAKE
    assert settings.judge.endpoint.transport is TransportKind.FAKE


def test_load_settings_treats_blank_values_as_unset() -> None:
    blank_environment = dict.fromkeys(read_env_example_entries(), "")
    loaded = load_settings(blank_environment)
    expected_embedding = Settings().embedding.model_copy(
        update={"query_prefix": "", "document_prefix": ""}
    )
    assert loaded == Settings(embedding=expected_embedding)


def test_load_settings_reads_embedding_variables() -> None:
    settings = load_settings(
        {
            "EMBEDDING_TRANSPORT": "http",
            "EMBEDDING_BASE_URL": SAMPLE_URL,
            "EMBEDDING_MODEL_NAME": "intfloat/multilingual-e5-base",
            "EMBEDDING_TIMEOUT_SECONDS": str(SAMPLE_TIMEOUT_SECONDS),
            "EMBEDDING_API_TOKEN": SAMPLE_CREDENTIAL,
            "EMBEDDING_DIMENSION": str(SAMPLE_DIMENSION),
            "EMBEDDING_MAX_INPUT_TOKENS": str(SAMPLE_MAX_INPUT_TOKENS),
            "EMBEDDING_QUERY_PREFIX": "q: ",
            "EMBEDDING_DOCUMENT_PREFIX": "d: ",
            "EMBEDDING_TOKENIZER_FILE": "models/embedding.json",
        }
    )
    embedding = settings.embedding
    assert embedding.endpoint.transport is TransportKind.HTTP
    assert embedding.endpoint.base_url == SAMPLE_URL
    assert embedding.endpoint.model_name == "intfloat/multilingual-e5-base"
    assert embedding.endpoint.timeout_seconds == SAMPLE_TIMEOUT_SECONDS
    assert embedding.endpoint.api_token is not None
    assert embedding.endpoint.api_token.get_secret_value() == SAMPLE_CREDENTIAL
    assert embedding.dimension == SAMPLE_DIMENSION
    assert embedding.max_input_tokens == SAMPLE_MAX_INPUT_TOKENS
    assert (embedding.query_prefix, embedding.document_prefix) == ("q: ", "d: ")


def test_load_settings_treats_empty_embedding_prefixes_as_no_prefix() -> None:
    settings = load_settings(
        {"EMBEDDING_QUERY_PREFIX": "", "EMBEDDING_DOCUMENT_PREFIX": ""}
    )
    assert settings.embedding.query_prefix == ""
    assert settings.embedding.document_prefix == ""


def test_load_settings_uses_default_embedding_prefixes_when_unset() -> None:
    embedding = load_settings({}).embedding
    assert embedding.query_prefix == "query: "
    assert embedding.document_prefix == "passage: "


def test_load_settings_still_uses_default_for_empty_model_name() -> None:
    assert load_settings({"EMBEDDING_MODEL_NAME": ""}).embedding.endpoint.model_name


def test_load_settings_requires_embedding_token_for_http_transport() -> None:
    with pytest.raises(SettingsError, match="EMBEDDING_API_TOKEN"):
        load_settings({"EMBEDDING_TRANSPORT": "http", "EMBEDDING_BASE_URL": SAMPLE_URL})


def test_load_settings_reads_rerank_variables() -> None:
    settings = load_settings(
        {
            "RERANK_TRANSPORT": "local",
            "RERANK_MODEL_NAME": "BAAI/bge-reranker-v2-m3",
            "RERANK_MAX_INPUT_TOKENS": str(SAMPLE_MAX_INPUT_TOKENS),
        }
    )
    assert settings.rerank.endpoint.transport is TransportKind.LOCAL
    assert settings.rerank.endpoint.model_name == "BAAI/bge-reranker-v2-m3"
    assert settings.rerank.max_input_tokens == SAMPLE_MAX_INPUT_TOKENS


def test_load_settings_reads_generation_and_judge_variables() -> None:
    settings = load_settings(
        {
            "GENERATION_BASE_MODEL_NAME": "Qwen/Qwen3-14B",
            "GENERATION_TUNED_MODEL_NAME": "kant4-tuned",
            "GENERATION_TUNED_BASE_MODEL_ID": "Qwen/Qwen3-14B",
            "GENERATION_TUNED_ADAPTER_COMMIT_SHA": "abc1234",
            "JUDGE_MODEL_NAME": "judge-model",
            "JUDGE_TIMEOUT_SECONDS": str(SAMPLE_TIMEOUT_SECONDS),
        }
    )
    assert settings.generation.base.endpoint.model_name == "Qwen/Qwen3-14B"
    assert settings.generation.base.adapter_commit_sha is None
    assert settings.generation.tuned.endpoint.model_name == "kant4-tuned"
    assert settings.generation.tuned.base_model_id == "Qwen/Qwen3-14B"
    assert settings.generation.tuned.adapter_commit_sha == "abc1234"
    assert settings.judge.endpoint.model_name == "judge-model"
    assert settings.judge.endpoint.timeout_seconds == SAMPLE_TIMEOUT_SECONDS


def test_load_settings_reads_retrieval_context_api_and_log_variables() -> None:
    settings = load_settings(
        {
            "RETRIEVAL_K": str(SAMPLE_RETRIEVAL_COUNT),
            "RETRIEVAL_MODE": "naive",
            "RETRIEVAL_SCORE_THRESHOLD": str(SAMPLE_THRESHOLD),
            "CONTEXT_MAX_INPUT_TOKENS": str(SAMPLE_MAX_INPUT_TOKENS),
            "CONTEXT_RESERVED_OUTPUT_TOKENS": str(SAMPLE_RESERVED_OUTPUT_TOKENS),
            "API_PORT": str(SAMPLE_PORT),
            "LOG_LEVEL": "debug",
        }
    )
    assert settings.retrieval.default_count == SAMPLE_RETRIEVAL_COUNT
    assert settings.retrieval.default_mode is RetrievalModeSetting.NAIVE
    assert settings.retrieval.score_threshold == SAMPLE_THRESHOLD
    assert settings.context.max_input_tokens == SAMPLE_MAX_INPUT_TOKENS
    assert settings.context.reserved_output_tokens == SAMPLE_RESERVED_OUTPUT_TOKENS
    assert settings.api.port == SAMPLE_PORT
    assert settings.log_level is LogLevel.DEBUG


def test_load_settings_reads_index_and_documents_folder_variables() -> None:
    settings = load_settings(
        {
            "INDEX_DIR": "build/index",
            "INDEX_NAME": "findart-v1",
            "DOCUMENTS_DIR": "data/raw/findart_documents",
        }
    )
    assert settings.index.directory == Path("build/index")
    assert settings.index.name == "findart-v1"
    assert settings.index.documents_directory == Path("data/raw/findart_documents")


def test_load_settings_uses_default_index_settings_when_variables_are_blank() -> None:
    settings = load_settings(
        {"INDEX_DIR": "  ", "INDEX_NAME": "", "DOCUMENTS_DIR": " "}
    )
    assert settings.index == IndexSettings()


def test_load_settings_defaults_to_json_store_without_qdrant_or_waiting() -> None:
    index_settings = load_settings({}).index
    assert index_settings.store is IndexStoreKind.JSON
    assert index_settings.qdrant_url is None
    assert (
        index_settings.qdrant_timeout_seconds == IndexSettings().qdrant_timeout_seconds
    )
    assert index_settings.wait_seconds == 0


def test_load_settings_reads_qdrant_index_store_variables() -> None:
    settings = load_settings(
        {
            "INDEX_STORE": "Qdrant",
            "QDRANT_URL": SAMPLE_QDRANT_URL,
            "QDRANT_TIMEOUT_SECONDS": str(SAMPLE_TIMEOUT_SECONDS),
            "INDEX_WAIT_SECONDS": str(SAMPLE_WAIT_SECONDS),
        }
    )
    assert settings.index.store is IndexStoreKind.QDRANT
    assert settings.index.qdrant_url == SAMPLE_QDRANT_URL
    assert settings.index.qdrant_timeout_seconds == SAMPLE_TIMEOUT_SECONDS
    assert settings.index.wait_seconds == SAMPLE_WAIT_SECONDS


def test_load_settings_keeps_qdrant_url_unused_for_json_store() -> None:
    settings = load_settings({"INDEX_STORE": "json", "QDRANT_URL": SAMPLE_QDRANT_URL})
    assert settings.index.store is IndexStoreKind.JSON
    assert settings.index.qdrant_url == SAMPLE_QDRANT_URL


def test_load_settings_reads_wait_seconds_zero_as_single_check() -> None:
    assert load_settings({"INDEX_WAIT_SECONDS": "0"}).index.wait_seconds == 0


def test_load_settings_defaults_to_no_session_store_and_no_database_address() -> None:
    session_settings = load_settings({}).session
    assert session_settings.store is SessionStoreKind.NONE
    assert session_settings.database_url is None
    assert session_settings == SessionSettings()


def test_load_settings_reads_postgres_session_store_variables() -> None:
    settings = load_settings(
        {
            "SESSION_STORE": "Postgres",
            "DATABASE_URL": SAMPLE_DATABASE_URL,
            "DATABASE_TIMEOUT_SECONDS": str(SAMPLE_TIMEOUT_SECONDS),
            "DATABASE_POOL_MAX": str(SAMPLE_POOL_MAX),
        }
    )
    session_settings = settings.session
    assert session_settings.store is SessionStoreKind.POSTGRES
    assert session_settings.database_url is not None
    assert session_settings.database_url.get_secret_value() == SAMPLE_DATABASE_URL
    assert session_settings.database_timeout_seconds == SAMPLE_TIMEOUT_SECONDS
    assert session_settings.database_pool_max == SAMPLE_POOL_MAX


def test_load_settings_accepts_the_short_postgres_scheme() -> None:
    settings = load_settings(
        {"SESSION_STORE": "postgres", "DATABASE_URL": "postgres://kant4@postgres/kant4"}
    )
    assert settings.session.database_url is not None


def test_load_settings_keeps_the_database_address_unused_for_the_none_store() -> None:
    settings = load_settings(
        {"SESSION_STORE": "none", "DATABASE_URL": SAMPLE_DATABASE_URL}
    )
    assert settings.session.store is SessionStoreKind.NONE
    assert settings.session.database_url is not None


def test_load_settings_error_for_the_database_address_does_not_contain_the_value() -> (
    None
):
    with pytest.raises(SettingsError) as raised:
        load_settings(
            {
                "SESSION_STORE": "postgres",
                "DATABASE_URL": "mysql://kant4:sample-credential-value@host/db",
            }
        )
    assert "sample-credential-value" not in str(raised.value)
    assert "mysql://" not in str(raised.value)


def test_load_settings_reads_observability_variables_when_enabled() -> None:
    public_value, private_value = SAMPLE_KEY_NAME_PAIR
    settings = load_settings(
        {
            "LANGFUSE_ENABLED": "true",
            "LANGFUSE_PUBLIC_KEY": public_value,
            "LANGFUSE_SECRET_KEY": private_value,
            "LANGFUSE_HOST": SAMPLE_URL,
        }
    )
    observability = settings.observability
    assert observability.enabled is True
    assert observability.public_key is not None
    assert observability.public_key.get_secret_value() == public_value
    assert observability.secret_key is not None
    assert observability.secret_key.get_secret_value() == private_value
    assert observability.host == SAMPLE_URL


def test_load_settings_keeps_observability_off_without_enabled_flag() -> None:
    settings = load_settings({"LANGFUSE_HOST": SAMPLE_URL})
    assert settings.observability.enabled is False
    assert settings.observability.public_key is None
    assert settings.observability.host == SAMPLE_URL


def test_load_settings_does_not_require_base_url_for_local_transport() -> None:
    settings = load_settings({"GENERATION_TUNED_TRANSPORT": "local"})
    assert settings.generation.tuned.endpoint.transport is TransportKind.LOCAL
    assert settings.generation.tuned.endpoint.base_url is None


def test_load_settings_reads_os_environ_when_no_mapping_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("API_PORT", str(SAMPLE_PORT))
    assert load_settings().api.port == SAMPLE_PORT


def test_load_settings_ignores_os_environ_when_mapping_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("API_PORT", str(SAMPLE_PORT))
    assert load_settings({}).api.port != SAMPLE_PORT


@pytest.mark.parametrize(
    ("environment", "variable_name"),
    [
        ({"EMBEDDING_TRANSPORT": "carrier-pigeon"}, "EMBEDDING_TRANSPORT"),
        ({"EMBEDDING_DIMENSION": "abc"}, "EMBEDDING_DIMENSION"),
        ({"EMBEDDING_DIMENSION": "0"}, "EMBEDDING_DIMENSION"),
        ({"EMBEDDING_MAX_INPUT_TOKENS": "-5"}, "EMBEDDING_MAX_INPUT_TOKENS"),
        ({"EMBEDDING_TIMEOUT_SECONDS": "0"}, "EMBEDDING_TIMEOUT_SECONDS"),
        ({"RERANK_TIMEOUT_SECONDS": "nan"}, "RERANK_TIMEOUT_SECONDS"),
        ({"RERANK_MAX_INPUT_TOKENS": "many"}, "RERANK_MAX_INPUT_TOKENS"),
        ({"GENERATION_BASE_TIMEOUT_SECONDS": "-1"}, "GENERATION_BASE_TIMEOUT_SECONDS"),
        ({"GENERATION_TUNED_TRANSPORT": "http"}, "GENERATION_TUNED_BASE_URL"),
        (
            {"JUDGE_TRANSPORT": "http", "JUDGE_BASE_URL": "ftp://models.invalid"},
            "JUDGE_BASE_URL",
        ),
        ({"RETRIEVAL_K": "51"}, "RETRIEVAL_K"),
        ({"RETRIEVAL_K": "zero"}, "RETRIEVAL_K"),
        ({"RETRIEVAL_MODE": "fuzzy"}, "RETRIEVAL_MODE"),
        ({"RETRIEVAL_SCORE_THRESHOLD": "high"}, "RETRIEVAL_SCORE_THRESHOLD"),
        (
            {
                "CONTEXT_MAX_INPUT_TOKENS": "100",
                "CONTEXT_RESERVED_OUTPUT_TOKENS": "100",
            },
            "CONTEXT_RESERVED_OUTPUT_TOKENS",
        ),
        ({"CONTEXT_MAX_INPUT_TOKENS": "lots"}, "CONTEXT_MAX_INPUT_TOKENS"),
        ({"LANGFUSE_ENABLED": "maybe"}, "LANGFUSE_ENABLED"),
        ({"LANGFUSE_ENABLED": "true"}, "LANGFUSE_PUBLIC_KEY"),
        (
            {"LANGFUSE_ENABLED": "true", "LANGFUSE_PUBLIC_KEY": "public-value"},
            "LANGFUSE_SECRET_KEY",
        ),
        (
            {
                "LANGFUSE_ENABLED": "true",
                "LANGFUSE_PUBLIC_KEY": "public-value",
                "LANGFUSE_SECRET_KEY": "private-value",
            },
            "LANGFUSE_HOST",
        ),
        ({"LANGFUSE_HOST": "not-an-address"}, "LANGFUSE_HOST"),
        ({"INDEX_STORE": "sqlite"}, "INDEX_STORE"),
        ({"INDEX_STORE": "qdrant"}, "QDRANT_URL"),
        ({"INDEX_STORE": "qdrant", "QDRANT_URL": "qdrant:6333"}, "QDRANT_URL"),
        (
            {"INDEX_STORE": "qdrant", "QDRANT_URL": "ftp://qdrant:6333"},
            "QDRANT_URL",
        ),
        ({"QDRANT_URL": "not-an-address"}, "QDRANT_URL"),
        ({"QDRANT_TIMEOUT_SECONDS": "0"}, "QDRANT_TIMEOUT_SECONDS"),
        ({"QDRANT_TIMEOUT_SECONDS": "-3"}, "QDRANT_TIMEOUT_SECONDS"),
        ({"QDRANT_TIMEOUT_SECONDS": "soon"}, "QDRANT_TIMEOUT_SECONDS"),
        ({"INDEX_WAIT_SECONDS": "-1"}, "INDEX_WAIT_SECONDS"),
        ({"INDEX_WAIT_SECONDS": "soon"}, "INDEX_WAIT_SECONDS"),
        ({"INDEX_WAIT_SECONDS": "1.5"}, "INDEX_WAIT_SECONDS"),
        ({"SESSION_STORE": "sqlite"}, "SESSION_STORE"),
        ({"SESSION_STORE": "postgres"}, "DATABASE_URL"),
        (
            {"SESSION_STORE": "postgres", "DATABASE_URL": "postgres-host:5432/db"},
            "DATABASE_URL",
        ),
        (
            {"SESSION_STORE": "postgres", "DATABASE_URL": "http://postgres:5432/db"},
            "DATABASE_URL",
        ),
        ({"DATABASE_URL": "not-an-address"}, "DATABASE_URL"),
        ({"DATABASE_TIMEOUT_SECONDS": "0"}, "DATABASE_TIMEOUT_SECONDS"),
        ({"DATABASE_TIMEOUT_SECONDS": "-2"}, "DATABASE_TIMEOUT_SECONDS"),
        ({"DATABASE_TIMEOUT_SECONDS": "soon"}, "DATABASE_TIMEOUT_SECONDS"),
        ({"DATABASE_POOL_MAX": "0"}, "DATABASE_POOL_MAX"),
        ({"DATABASE_POOL_MAX": "many"}, "DATABASE_POOL_MAX"),
        ({"DATABASE_POOL_MAX": "2.5"}, "DATABASE_POOL_MAX"),
        ({"API_PORT": "70000"}, "API_PORT"),
        ({"API_PORT": "http"}, "API_PORT"),
        ({"LOG_LEVEL": "loud"}, "LOG_LEVEL"),
    ],
)
def test_load_settings_raises_settings_error_naming_the_variable(
    environment: dict[str, str], variable_name: str
) -> None:
    with pytest.raises(SettingsError) as raised:
        load_settings(environment)
    assert raised.value.variable_name == variable_name
    assert variable_name in str(raised.value)


def test_load_settings_error_does_not_contain_the_given_value() -> None:
    with pytest.raises(SettingsError) as raised:
        load_settings({"EMBEDDING_DIMENSION": "leaky-value"})
    assert "leaky-value" not in str(raised.value)


def test_load_settings_error_for_token_does_not_contain_token_value() -> None:
    with pytest.raises(SettingsError) as raised:
        load_settings(
            {"JUDGE_API_TOKEN": SAMPLE_CREDENTIAL, "JUDGE_TIMEOUT_SECONDS": "zero"}
        )
    assert SAMPLE_CREDENTIAL not in str(raised.value)


def test_env_example_lists_every_variable_the_loader_reads() -> None:
    missing_names = read_names_the_loader_requests() - set(read_env_example_entries())
    assert missing_names == set()


def test_env_example_names_unread_by_the_loader_match_non_loader_names() -> None:
    ignored_names = set(read_env_example_entries()) - read_names_the_loader_requests()
    assert ignored_names == NON_LOADER_VARIABLE_NAMES


def test_env_example_leaves_every_value_blank() -> None:
    assert set(read_env_example_entries().values()) == {""}


CHAT_PREFIXES = ["GENERATION_BASE", "GENERATION_TUNED", "JUDGE"]
SAMPLE_ENDPOINT_URL = "https://sample.endpoints.huggingface.cloud"


def build_chat_http_environment(prefix: str, base_url: str) -> dict[str, str]:
    return {
        f"{prefix}_TRANSPORT": "http",
        f"{prefix}_BASE_URL": base_url,
        f"{prefix}_API_TOKEN": SAMPLE_CREDENTIAL,
    }


@pytest.mark.parametrize("prefix", CHAT_PREFIXES)
@pytest.mark.parametrize("suffix", ["", "/"])
def test_load_settings_accepts_chat_http_endpoint(prefix: str, suffix: str) -> None:
    environment = build_chat_http_environment(prefix, SAMPLE_ENDPOINT_URL + suffix)
    load_settings(environment)


@pytest.mark.parametrize("prefix", CHAT_PREFIXES)
def test_load_settings_requires_chat_token_for_http_transport(prefix: str) -> None:
    environment = build_chat_http_environment(prefix, SAMPLE_ENDPOINT_URL)
    del environment[f"{prefix}_API_TOKEN"]
    with pytest.raises(SettingsError, match=f"{prefix}_API_TOKEN"):
        load_settings(environment)


@pytest.mark.parametrize("prefix", CHAT_PREFIXES)
def test_load_settings_requires_chat_base_url_for_http_transport(prefix: str) -> None:
    environment = build_chat_http_environment(prefix, SAMPLE_ENDPOINT_URL)
    del environment[f"{prefix}_BASE_URL"]
    with pytest.raises(SettingsError, match=f"{prefix}_BASE_URL"):
        load_settings(environment)


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://sample.endpoints.huggingface.cloud",
        "https://sample.endpoints.huggingface.cloud/v1",
        "https://sample.endpoints.huggingface.cloud/?a=b",
        "https://user:pw@sample.endpoints.huggingface.cloud",
    ],
)
def test_load_settings_rejects_chat_base_url_shape_without_echoing_value(
    bad_url: str,
) -> None:
    environment = build_chat_http_environment("JUDGE", bad_url)
    with pytest.raises(SettingsError, match="JUDGE_BASE_URL") as raised:
        load_settings(environment)
    assert SAMPLE_CREDENTIAL not in str(raised.value)
    assert "pw@" not in str(raised.value)
