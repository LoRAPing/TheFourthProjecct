import pytest
from pydantic import SecretStr

from kant4.model_client.factory import (
    create_decision_transport,
    create_yes_no_decider,
)
from kant4.model_client.transports import FakeDecisionTransport, HttpDecisionTransport
from kant4.shared_model.errors import InvalidInputError
from kant4.shared_model.types import YesNoQuestion
from kant4.util import DecisionSettings, ModelEndpointSettings, Settings, TransportKind

DECISIONS_URL = "https://api.sample.invalid/v1/decisions"
SAMPLE_CREDENTIAL = "sample-token-value"


def build_decision_settings(
    transport: TransportKind,
    base_url: str | None = None,
    api_token: str | None = None,
) -> DecisionSettings:
    return DecisionSettings(
        endpoint=ModelEndpointSettings(
            transport=transport,
            base_url=base_url,
            model_name="typesafe/jev-1.14",
            api_token=None if api_token is None else SecretStr(api_token),
        )
    )


def test_create_decision_transport_returns_fake_by_default() -> None:
    assert isinstance(
        create_decision_transport(DecisionSettings()), FakeDecisionTransport
    )


def test_create_decision_transport_returns_http_with_url_and_token() -> None:
    settings = build_decision_settings(
        TransportKind.HTTP, DECISIONS_URL, SAMPLE_CREDENTIAL
    )
    assert isinstance(create_decision_transport(settings), HttpDecisionTransport)


@pytest.mark.parametrize(
    ("base_url", "api_token", "missing_name"),
    [
        (None, SAMPLE_CREDENTIAL, "DECISION_BASE_URL"),
        (DECISIONS_URL, None, "DECISION_API_TOKEN"),
    ],
)
def test_create_decision_transport_requires_http_url_and_token(
    base_url: str | None, api_token: str | None, missing_name: str
) -> None:
    settings = build_decision_settings(TransportKind.HTTP, base_url, api_token)
    with pytest.raises(InvalidInputError, match=missing_name):
        create_decision_transport(settings)


def test_create_decision_transport_rejects_local_transport() -> None:
    with pytest.raises(InvalidInputError, match="decision"):
        create_decision_transport(build_decision_settings(TransportKind.LOCAL))


async def test_fake_decider_always_answers_yes() -> None:
    decider = create_yes_no_decider(Settings())
    estimate = await decider.estimate_yes_probability(
        "회사 없는 질문", YesNoQuestion(instructions="지시")
    )
    assert estimate.yes_probability == 1.0
