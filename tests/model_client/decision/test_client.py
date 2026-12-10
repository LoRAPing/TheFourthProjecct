import pytest

from kant4.model_client.decision import TransportBackedYesNoDecider
from kant4.model_client.transports import (
    DecisionReply,
    DecisionRequest,
    FakeDecisionTransport,
)
from kant4.shared_model.errors import ModelCallError, ModelTimeoutError
from kant4.shared_model.interfaces import YesNoDecider
from kant4.shared_model.types import TokenUsage, YesNoQuestion
from tests.model_client.builders import TEST_TIMEOUT_SECONDS

STATE_TEXT = "삼성전자 매출은?"
MODEL_NAME = "test-decision"
LEAKY_MESSAGE = "connect failed: https://host.invalid/v1?api_key=leaky-value"
USAGE_INPUT_TOKENS = 20
USAGE_OUTPUT_TOKENS = 3
NO_PROBABILITY = 0.04


class ScriptedDecisionTransport:
    def __init__(self, reply: DecisionReply) -> None:
        self._reply = reply
        self.received_requests: list[DecisionRequest] = []

    async def send_decision_request(self, request: DecisionRequest) -> DecisionReply:
        self.received_requests.append(request)
        return self._reply


class RaisingDecisionTransport:
    def __init__(self, failure: Exception) -> None:
        self._failure = failure

    async def send_decision_request(self, request: DecisionRequest) -> DecisionReply:
        raise self._failure


def build_question() -> YesNoQuestion:
    return YesNoQuestion(instructions="회사가 있나", true_criterion="있다")


async def test_decider_conforms_to_yes_no_decider_protocol() -> None:
    decider = TransportBackedYesNoDecider(
        FakeDecisionTransport(), MODEL_NAME, TEST_TIMEOUT_SECONDS
    )
    assert isinstance(decider, YesNoDecider)
    estimate = await decider.estimate_yes_probability(STATE_TEXT, build_question())
    assert estimate.yes_probability == 1.0
    assert estimate.token_usage is None


async def test_decider_sends_model_state_question_and_timeout() -> None:
    transport = ScriptedDecisionTransport(DecisionReply(yes_probability=0.3))
    decider = TransportBackedYesNoDecider(transport, MODEL_NAME, TEST_TIMEOUT_SECONDS)
    await decider.estimate_yes_probability(STATE_TEXT, build_question())
    assert transport.received_requests == [
        DecisionRequest(
            model_name=MODEL_NAME,
            state_text=STATE_TEXT,
            question=build_question(),
            timeout_seconds=TEST_TIMEOUT_SECONDS,
        )
    ]


async def test_decider_returns_probability_and_token_usage() -> None:
    reply = DecisionReply(
        yes_probability=NO_PROBABILITY,
        input_tokens=USAGE_INPUT_TOKENS,
        output_tokens=USAGE_OUTPUT_TOKENS,
    )
    decider = TransportBackedYesNoDecider(
        ScriptedDecisionTransport(reply), MODEL_NAME, TEST_TIMEOUT_SECONDS
    )
    estimate = await decider.estimate_yes_probability(STATE_TEXT, build_question())
    assert estimate.yes_probability == NO_PROBABILITY
    assert estimate.token_usage == TokenUsage(
        input_tokens=USAGE_INPUT_TOKENS, output_tokens=USAGE_OUTPUT_TOKENS
    )


async def test_decider_converts_timeout_without_leaking_the_message() -> None:
    decider = TransportBackedYesNoDecider(
        RaisingDecisionTransport(TimeoutError(LEAKY_MESSAGE)),
        MODEL_NAME,
        TEST_TIMEOUT_SECONDS,
    )
    with pytest.raises(ModelTimeoutError) as raised:
        await decider.estimate_yes_probability(STATE_TEXT, build_question())
    assert "leaky-value" not in raised.value.message


async def test_decider_converts_connection_failure() -> None:
    decider = TransportBackedYesNoDecider(
        RaisingDecisionTransport(ConnectionError(LEAKY_MESSAGE)),
        MODEL_NAME,
        TEST_TIMEOUT_SECONDS,
    )
    with pytest.raises(ModelCallError) as raised:
        await decider.estimate_yes_probability(STATE_TEXT, build_question())
    assert "leaky-value" not in raised.value.message
