import pytest

from kant4.model_client.generation.chat_call import (
    build_chat_request,
    calculate_token_usage,
    convert_reply_to_response,
    request_chat_response,
)
from kant4.model_client.transports import ChatReply, ChatTransport, FakeChatTransport
from kant4.shared_model.errors import ModelCallError, ModelTimeoutError
from kant4.shared_model.types import (
    ChatMessage,
    GenConfig,
    ModelInput,
    ModelResponse,
    TokenUsage,
)
from tests.model_client.builders import TEST_TIMEOUT_SECONDS, build_chat_model_ref
from tests.model_client.failing_transports import (
    LEAKY_FAILURE_MESSAGE,
    ConnectionFailureChatTransport,
    TimeoutChatTransport,
)
from tests.shared_model.factories import build_gen_config, build_model_input

SAMPLED_TEMPERATURE = 0.7
SAMPLED_MAX_NEW_TOKENS = 128
INPUT_TOKENS = 11
OUTPUT_TOKENS = 5
LATENCY_MS = 42.5


def build_two_message_input() -> ModelInput:
    return ModelInput(
        messages=[
            ChatMessage(role="system", content="규칙"),
            ChatMessage(role="user", content="질문"),
        ],
        chunks_used=["doc-1#0"],
        prompt_version="v1",
        input_hash="hash-1",
    )


def build_sampled_gen_config() -> GenConfig:
    return GenConfig(
        do_sample=True,
        temperature=SAMPLED_TEMPERATURE,
        max_new_tokens=SAMPLED_MAX_NEW_TOKENS,
        stop_tokens=["</s>", "\n\n"],
    )


async def request_default_chat_response(transport: ChatTransport) -> ModelResponse:
    return await request_chat_response(
        transport,
        build_chat_model_ref(),
        TEST_TIMEOUT_SECONDS,
        build_model_input(),
        build_gen_config(),
    )


def test_build_chat_request_copies_messages_without_changing_them() -> None:
    request = build_chat_request(
        build_chat_model_ref(),
        TEST_TIMEOUT_SECONDS,
        build_two_message_input(),
        build_gen_config(),
    )
    assert request.messages == tuple(build_two_message_input().messages)
    assert request.model_name == build_chat_model_ref().model_name


def test_build_chat_request_copies_generation_config_and_timeout() -> None:
    request = build_chat_request(
        build_chat_model_ref(),
        TEST_TIMEOUT_SECONDS,
        build_model_input(),
        build_sampled_gen_config(),
    )
    assert request.do_sample is True
    assert request.temperature == SAMPLED_TEMPERATURE
    assert request.max_new_tokens == SAMPLED_MAX_NEW_TOKENS
    assert request.stop_tokens == ("</s>", "\n\n")
    assert request.timeout_seconds == TEST_TIMEOUT_SECONDS


def test_calculate_token_usage_returns_none_when_both_counts_unknown() -> None:
    assert calculate_token_usage(ChatReply(text="응답")) is None


def test_calculate_token_usage_keeps_unknown_side_as_none() -> None:
    usage = calculate_token_usage(ChatReply(text="응답", input_tokens=INPUT_TOKENS))
    assert usage == TokenUsage(input_tokens=INPUT_TOKENS, output_tokens=None)


def test_convert_reply_to_response_marks_stop_as_completed() -> None:
    reply = ChatReply(
        text="응답", input_tokens=INPUT_TOKENS, output_tokens=OUTPUT_TOKENS
    )
    response = convert_reply_to_response(reply, LATENCY_MS)
    assert response.status == "completed"
    assert response.text == "응답"
    assert response.latency_ms == LATENCY_MS
    assert response.token_usage == TokenUsage(
        input_tokens=INPUT_TOKENS, output_tokens=OUTPUT_TOKENS
    )


def test_convert_reply_to_response_marks_length_as_truncated() -> None:
    response = convert_reply_to_response(
        ChatReply(text="끊긴 응", finish_reason="length"), LATENCY_MS
    )
    assert response.status == "truncated"
    assert response.text == "끊긴 응"


async def test_request_chat_response_sends_request_with_timeout_to_transport() -> None:
    transport = FakeChatTransport(replies=[ChatReply(text="응답")])
    response = await request_default_chat_response(transport)
    assert response.text == "응답"
    assert response.latency_ms is not None
    assert transport.received_requests[0].timeout_seconds == TEST_TIMEOUT_SECONDS


async def test_request_chat_response_does_not_raise_when_output_is_truncated() -> None:
    transport = FakeChatTransport(
        replies=[ChatReply(text="끊긴 응", finish_reason="length")]
    )
    response = await request_default_chat_response(transport)
    assert response.status == "truncated"


async def test_request_chat_response_converts_timeout() -> None:
    with pytest.raises(ModelTimeoutError) as raised:
        await request_default_chat_response(TimeoutChatTransport())
    assert LEAKY_FAILURE_MESSAGE not in raised.value.message


async def test_request_chat_response_converts_connection_failure() -> None:
    with pytest.raises(ModelCallError) as raised:
        await request_default_chat_response(ConnectionFailureChatTransport())
    assert not isinstance(raised.value, ModelTimeoutError)
    assert "leaky-value" not in raised.value.message


async def test_request_chat_response_lets_empty_fake_transport_error_through() -> None:
    with pytest.raises(ModelCallError):
        await request_default_chat_response(FakeChatTransport())
