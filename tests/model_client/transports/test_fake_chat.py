import pytest

from kant4.model_client.transports import (
    ChatReply,
    ChatRequest,
    ChatTransport,
    FakeChatTransport,
    build_echo_reply,
)
from kant4.shared_model.errors import InvalidInputError, ModelCallError
from kant4.shared_model.types import ChatMessage

TIMEOUT_SECONDS = 7.0
MAX_NEW_TOKENS = 64
SYSTEM_WORD_COUNT = 2
USER_WORD_COUNT = 3


def build_chat_request(messages: tuple[ChatMessage, ...]) -> ChatRequest:
    return ChatRequest(
        model_name="fake-model",
        messages=messages,
        do_sample=False,
        temperature=None,
        max_new_tokens=MAX_NEW_TOKENS,
        stop_tokens=(),
        timeout_seconds=TIMEOUT_SECONDS,
    )


def build_two_message_request() -> ChatRequest:
    return build_chat_request(
        (
            ChatMessage(role="system", content="규칙 안내"),
            ChatMessage(role="user", content="배송 지연 보상"),
        )
    )


def test_fake_chat_transport_satisfies_chat_transport_protocol() -> None:
    assert isinstance(FakeChatTransport(), ChatTransport)


async def test_fake_chat_transport_returns_replies_in_order() -> None:
    first_reply = ChatReply(text="첫째")
    second_reply = ChatReply(text="둘째", finish_reason="length")
    transport = FakeChatTransport(replies=[first_reply, second_reply])
    request = build_two_message_request()
    assert await transport.send_chat_request(request) == first_reply
    assert await transport.send_chat_request(request) == second_reply


async def test_fake_chat_transport_raises_model_call_error_when_exhausted() -> None:
    transport = FakeChatTransport(replies=[ChatReply(text="하나")])
    request = build_two_message_request()
    await transport.send_chat_request(request)
    with pytest.raises(ModelCallError):
        await transport.send_chat_request(request)


async def test_fake_chat_transport_raises_model_call_error_without_replies() -> None:
    with pytest.raises(ModelCallError):
        await FakeChatTransport().send_chat_request(build_two_message_request())


async def test_fake_chat_transport_applies_reply_rule_to_every_request() -> None:
    transport = FakeChatTransport(reply_rule=build_echo_reply)
    request = build_two_message_request()
    first_reply = await transport.send_chat_request(request)
    second_reply = await transport.send_chat_request(request)
    assert first_reply == second_reply


async def test_fake_chat_transport_records_received_requests() -> None:
    transport = FakeChatTransport(reply_rule=build_echo_reply)
    request = build_two_message_request()
    await transport.send_chat_request(request)
    assert transport.received_requests == [request]
    assert transport.received_requests[0].timeout_seconds == TIMEOUT_SECONDS


def test_fake_chat_transport_rejects_replies_together_with_rule() -> None:
    with pytest.raises(InvalidInputError):
        FakeChatTransport(replies=[ChatReply(text="하나")], reply_rule=build_echo_reply)


def test_build_echo_reply_repeats_last_message_with_token_counts() -> None:
    reply = build_echo_reply(build_two_message_request())
    assert reply.text.endswith("배송 지연 보상")
    assert reply.finish_reason == "stop"
    assert reply.input_tokens == SYSTEM_WORD_COUNT + USER_WORD_COUNT
    assert reply.output_tokens is not None
    assert reply.output_tokens > USER_WORD_COUNT


def test_build_echo_reply_handles_request_without_messages() -> None:
    reply = build_echo_reply(build_chat_request(()))
    assert reply.input_tokens == 0
    assert reply.text
