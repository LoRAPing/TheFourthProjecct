from kant4.model_client.generation import TransportBackedGenerator
from kant4.model_client.transports import ChatReply, FakeChatTransport
from kant4.shared_model.types import ModelRole
from tests.model_client.builders import (
    TEST_TIMEOUT_SECONDS,
    build_chat_model_ref,
    build_generator,
)
from tests.model_client.conformance import (
    assert_generator_conforms,
    assert_generator_converts_call_failure,
    assert_generator_converts_timeout,
    assert_generator_reports_truncation,
)
from tests.model_client.failing_transports import (
    ConnectionFailureChatTransport,
    TimeoutChatTransport,
)
from tests.shared_model.factories import build_gen_config, build_model_input


async def test_transport_backed_generator_conforms_to_generator_contract() -> None:
    await assert_generator_conforms(build_generator())


async def test_transport_backed_generator_reports_truncation_as_status() -> None:
    transport = FakeChatTransport(
        replies=[ChatReply(text="끊긴 응", finish_reason="length")]
    )
    await assert_generator_reports_truncation(build_generator(transport))


async def test_transport_backed_generator_converts_timeout() -> None:
    await assert_generator_converts_timeout(build_generator(TimeoutChatTransport()))


async def test_transport_backed_generator_converts_call_failure() -> None:
    await assert_generator_converts_call_failure(
        build_generator(ConnectionFailureChatTransport())
    )


def test_transport_backed_generator_exposes_model_ref() -> None:
    generator = TransportBackedGenerator(
        FakeChatTransport(), build_chat_model_ref(ModelRole.TUNED), TEST_TIMEOUT_SECONDS
    )
    assert generator.model_ref == build_chat_model_ref(ModelRole.TUNED)


async def test_generate_response_passes_messages_through_unchanged() -> None:
    transport = FakeChatTransport(replies=[ChatReply(text="응답")])
    model_input = build_model_input()
    await build_generator(transport).generate_response(model_input, build_gen_config())
    assert transport.received_requests[0].messages == tuple(model_input.messages)


async def test_generate_response_sends_timeout_to_transport() -> None:
    transport = FakeChatTransport(replies=[ChatReply(text="응답")])
    await build_generator(transport).generate_response(
        build_model_input(), build_gen_config()
    )
    assert transport.received_requests[0].timeout_seconds == TEST_TIMEOUT_SECONDS
