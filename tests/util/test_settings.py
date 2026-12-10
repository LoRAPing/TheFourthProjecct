from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from kant4.shared_model.types import RetrievalMode
from kant4.util import (
    ApiSettings,
    ContextSettings,
    EmbeddingSettings,
    IndexSettings,
    IndexStoreKind,
    LogLevel,
    ModelEndpointSettings,
    ObservabilitySettings,
    RerankSettings,
    RetrievalModeSetting,
    RetrievalSettings,
    SessionSettings,
    SessionStoreKind,
    Settings,
    TransportKind,
)
from tests.shared_model.helpers import assign_attribute

SAMPLE_CREDENTIAL = "sample-credential-value"
DEFAULT_PORT = 8000
DEFAULT_QDRANT_TIMEOUT_SECONDS = 10.0
DEFAULT_DATABASE_TIMEOUT_SECONDS = 2.0
DEFAULT_DATABASE_POOL_MAX = 4
SAMPLE_DATABASE_URL = "postgresql://kant4:sample-credential-value@postgres:5432/kant4"
DEFAULT_RETRIEVAL_COUNT = 5
OUT_OF_RANGE_PORT = 70000
OUT_OF_RANGE_RETRIEVAL_COUNT = 51
SMALL_CONTEXT_LIMIT = 100


def collect_transports(settings: Settings) -> list[TransportKind]:
    return [
        settings.embedding.endpoint.transport,
        settings.rerank.endpoint.transport,
        settings.generation.base.endpoint.transport,
        settings.generation.tuned.endpoint.transport,
        settings.judge.endpoint.transport,
    ]


def test_default_settings_use_fake_transport_for_every_role() -> None:
    assert set(collect_transports(Settings())) == {TransportKind.FAKE}


def test_default_settings_have_no_secrets_or_addresses() -> None:
    settings = Settings()
    endpoints = [
        settings.embedding.endpoint,
        settings.rerank.endpoint,
        settings.generation.base.endpoint,
        settings.generation.tuned.endpoint,
        settings.judge.endpoint,
    ]
    assert all(endpoint.api_token is None for endpoint in endpoints)
    assert all(endpoint.base_url is None for endpoint in endpoints)
    assert settings.observability == ObservabilitySettings()


def test_default_settings_name_each_role_model_distinctly() -> None:
    settings = Settings()
    model_names = {
        settings.embedding.endpoint.model_name,
        settings.rerank.endpoint.model_name,
        settings.generation.base.endpoint.model_name,
        settings.generation.tuned.endpoint.model_name,
        settings.judge.endpoint.model_name,
    }
    assert len(model_names) == len(collect_transports(settings))


def test_default_settings_have_usable_search_context_and_api_values() -> None:
    settings = Settings()
    assert settings.retrieval.default_count == DEFAULT_RETRIEVAL_COUNT
    assert settings.retrieval.default_mode is RetrievalModeSetting.HYBRID
    assert settings.retrieval.score_threshold is None
    assert settings.context.reserved_output_tokens < settings.context.max_input_tokens
    assert settings.api.port == DEFAULT_PORT
    assert settings.log_level is LogLevel.INFO
    assert settings.observability.enabled is False


def test_default_index_settings_use_the_json_store_without_waiting() -> None:
    index_settings = Settings().index
    assert index_settings.store is IndexStoreKind.JSON
    assert index_settings.qdrant_url is None
    assert index_settings.qdrant_timeout_seconds == DEFAULT_QDRANT_TIMEOUT_SECONDS
    assert index_settings.wait_seconds == 0


def test_index_store_kind_values_are_the_names_used_in_environment_variables() -> None:
    assert [kind.value for kind in IndexStoreKind] == ["json", "qdrant"]


@pytest.mark.parametrize("timeout_seconds", [0.0, -1.0])
def test_index_settings_reject_non_positive_qdrant_timeout(
    timeout_seconds: float,
) -> None:
    with pytest.raises(ValidationError):
        IndexSettings(qdrant_timeout_seconds=timeout_seconds)


def test_index_settings_reject_negative_wait_seconds() -> None:
    with pytest.raises(ValidationError):
        IndexSettings(wait_seconds=-1)


def test_index_settings_reject_unknown_store() -> None:
    with pytest.raises(ValidationError):
        IndexSettings.model_validate({"store": "sqlite"})


def test_default_session_settings_store_nothing_and_hold_no_address() -> None:
    session_settings = Settings().session
    assert session_settings.store is SessionStoreKind.NONE
    assert session_settings.database_url is None
    assert session_settings.database_timeout_seconds == DEFAULT_DATABASE_TIMEOUT_SECONDS
    assert session_settings.database_pool_max == DEFAULT_DATABASE_POOL_MAX


def test_session_store_kind_values_are_the_names_used_in_environment_variables() -> (
    None
):
    assert [kind.value for kind in SessionStoreKind] == ["none", "postgres"]


@pytest.mark.parametrize("timeout_seconds", [0.0, -1.0])
def test_session_settings_reject_non_positive_database_timeout(
    timeout_seconds: float,
) -> None:
    with pytest.raises(ValidationError):
        SessionSettings(database_timeout_seconds=timeout_seconds)


@pytest.mark.parametrize("pool_max", [0, -1])
def test_session_settings_reject_pool_max_below_one(pool_max: int) -> None:
    with pytest.raises(ValidationError):
        SessionSettings(database_pool_max=pool_max)


def test_session_settings_reject_unknown_store() -> None:
    with pytest.raises(ValidationError):
        SessionSettings.model_validate({"store": "sqlite"})


def test_session_settings_hide_the_database_address_in_repr_and_dump() -> None:
    settings = Settings(
        session=SessionSettings(database_url=SecretStr(SAMPLE_DATABASE_URL))
    )
    assert SAMPLE_CREDENTIAL not in repr(settings)
    assert SAMPLE_CREDENTIAL not in str(settings)
    assert SAMPLE_CREDENTIAL not in settings.model_dump_json()


def test_retrieval_mode_setting_values_match_shared_model_retrieval_mode() -> None:
    assert [mode.value for mode in RetrievalModeSetting] == [
        mode.value for mode in RetrievalMode
    ]


def test_settings_are_immutable() -> None:
    with pytest.raises(ValidationError):
        assign_attribute(Settings(), "log_level", LogLevel.DEBUG)


def test_settings_reject_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        Settings.model_validate({"unknown_field": 1})


def test_settings_repr_hides_api_token_value() -> None:
    endpoint = ModelEndpointSettings(
        model_name="model", api_token=SecretStr(SAMPLE_CREDENTIAL)
    )
    settings = Settings(embedding=EmbeddingSettings(endpoint=endpoint))
    assert SAMPLE_CREDENTIAL not in repr(settings)
    assert SAMPLE_CREDENTIAL not in str(settings)
    assert SAMPLE_CREDENTIAL not in settings.model_dump_json()


def test_observability_settings_hide_keys_in_repr() -> None:
    observability = ObservabilitySettings(
        enabled=True,
        public_key=SecretStr(SAMPLE_CREDENTIAL),
        secret_key=SecretStr(SAMPLE_CREDENTIAL),
    )
    assert SAMPLE_CREDENTIAL not in repr(observability)


@pytest.mark.parametrize("timeout_seconds", [0.0, -1.0])
def test_model_endpoint_settings_reject_non_positive_timeout(
    timeout_seconds: float,
) -> None:
    with pytest.raises(ValidationError):
        ModelEndpointSettings(model_name="model", timeout_seconds=timeout_seconds)


def test_model_endpoint_settings_reject_empty_model_name() -> None:
    with pytest.raises(ValidationError):
        ModelEndpointSettings(model_name="")


def test_model_endpoint_settings_reject_unknown_transport() -> None:
    with pytest.raises(ValidationError):
        ModelEndpointSettings.model_validate(
            {"transport": "carrier-pigeon", "model_name": "model"}
        )


@pytest.mark.parametrize("dimension", [0, -3])
def test_embedding_settings_reject_non_positive_dimension(dimension: int) -> None:
    with pytest.raises(ValidationError):
        EmbeddingSettings(dimension=dimension)


def test_rerank_settings_reject_non_positive_max_input_tokens() -> None:
    with pytest.raises(ValidationError):
        RerankSettings(max_input_tokens=0)


@pytest.mark.parametrize("count", [0, OUT_OF_RANGE_RETRIEVAL_COUNT])
def test_retrieval_settings_reject_count_outside_allowed_range(count: int) -> None:
    with pytest.raises(ValidationError):
        RetrievalSettings(default_count=count)


def test_context_settings_reject_reserved_output_not_below_input_limit() -> None:
    with pytest.raises(ValidationError):
        ContextSettings(
            max_input_tokens=SMALL_CONTEXT_LIMIT,
            reserved_output_tokens=SMALL_CONTEXT_LIMIT,
        )


@pytest.mark.parametrize("port", [0, OUT_OF_RANGE_PORT])
def test_api_settings_reject_port_outside_allowed_range(port: int) -> None:
    with pytest.raises(ValidationError):
        ApiSettings(port=port)


def test_default_index_settings_point_at_local_index_and_raw_data_folders() -> None:
    index = Settings().index
    assert index == IndexSettings()
    assert index.directory == Path(".index")
    assert index.name == "default"
    assert index.documents_directory == Path("data/raw")


def test_index_settings_reject_empty_index_name() -> None:
    with pytest.raises(ValidationError):
        IndexSettings(name="")


def test_index_settings_are_immutable() -> None:
    with pytest.raises(ValidationError):
        assign_attribute(IndexSettings(), "name", "other")
