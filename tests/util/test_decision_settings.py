import pytest
from pydantic import SecretStr, ValidationError

from kant4.util import (
    DecisionSettings,
    ModelEndpointSettings,
    Settings,
    SettingsError,
    TransportKind,
    load_settings,
)
from kant4.util.secret_masking import collect_secret_values

DECISIONS_URL = "https://api.sample.invalid/v1/decisions"
SAMPLE_CREDENTIAL = "sample-decision-credential"
SAMPLE_TIMEOUT_SECONDS = 7.5
DEFAULT_MODEL_NAME = "typesafe/jev-1.14"
DEFAULT_THRESHOLD = 0.5
CUSTOM_THRESHOLD = 0.8


def build_http_environment(**overrides: str) -> dict[str, str]:
    environment = {
        "DECISION_TRANSPORT": "http",
        "DECISION_BASE_URL": DECISIONS_URL,
        "DECISION_API_TOKEN": SAMPLE_CREDENTIAL,
    }
    environment.update(overrides)
    return environment


def test_default_decision_settings_use_fake_transport_and_pinned_model() -> None:
    decision = load_settings({}).decision
    assert decision.endpoint.transport is TransportKind.FAKE
    assert decision.endpoint.model_name == DEFAULT_MODEL_NAME
    assert decision.company_detection_threshold == DEFAULT_THRESHOLD
    assert decision == Settings().decision


def test_load_settings_reads_decision_variables() -> None:
    environment = build_http_environment(
        DECISION_MODEL_NAME="typesafe/jev-1.15",
        DECISION_TIMEOUT_SECONDS=str(SAMPLE_TIMEOUT_SECONDS),
        COMPANY_DETECTION_THRESHOLD=str(CUSTOM_THRESHOLD),
    )
    decision = load_settings(environment).decision
    assert decision.endpoint.transport is TransportKind.HTTP
    assert decision.endpoint.base_url == DECISIONS_URL
    assert decision.endpoint.model_name == "typesafe/jev-1.15"
    assert decision.endpoint.timeout_seconds == SAMPLE_TIMEOUT_SECONDS
    assert decision.endpoint.api_token == SecretStr(SAMPLE_CREDENTIAL)
    assert decision.company_detection_threshold == CUSTOM_THRESHOLD


def test_load_settings_requires_decision_url_for_http_transport() -> None:
    environment = build_http_environment(DECISION_BASE_URL="")
    with pytest.raises(SettingsError, match="DECISION_BASE_URL"):
        load_settings(environment)


def test_load_settings_requires_decision_token_for_http_transport() -> None:
    environment = build_http_environment(DECISION_API_TOKEN="")
    with pytest.raises(SettingsError, match="DECISION_API_TOKEN"):
        load_settings(environment)


def test_load_settings_rejects_non_https_decision_url() -> None:
    environment = build_http_environment(DECISION_BASE_URL="http://api.sample.invalid")
    with pytest.raises(SettingsError, match="DECISION_BASE_URL"):
        load_settings(environment)


@pytest.mark.parametrize("threshold", ["-0.1", "1.1", "abc", "nan"])
def test_load_settings_rejects_threshold_outside_probability_range(
    threshold: str,
) -> None:
    with pytest.raises(SettingsError, match="COMPANY_DETECTION_THRESHOLD"):
        load_settings({"COMPANY_DETECTION_THRESHOLD": threshold})


@pytest.mark.parametrize("threshold", ["0", "0.5", "1"])
def test_load_settings_accepts_threshold_bounds(threshold: str) -> None:
    decision = load_settings({"COMPANY_DETECTION_THRESHOLD": threshold}).decision
    assert decision.company_detection_threshold == float(threshold)


def test_decision_settings_reject_threshold_outside_probability_range() -> None:
    with pytest.raises(ValidationError):
        DecisionSettings(company_detection_threshold=1.5)


def test_collect_secret_values_includes_the_decision_token() -> None:
    settings = Settings(
        decision=DecisionSettings(
            endpoint=ModelEndpointSettings(
                transport=TransportKind.HTTP,
                base_url=DECISIONS_URL,
                model_name=DEFAULT_MODEL_NAME,
                api_token=SecretStr(SAMPLE_CREDENTIAL),
            )
        )
    )
    assert collect_secret_values(settings) == (SAMPLE_CREDENTIAL,)
