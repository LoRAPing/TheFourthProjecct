from kant4.model_client.judge import TransportBackedJudge
from kant4.model_client.transports import ChatReply, FakeChatTransport
from kant4.shared_model.types import ModelRole
from tests.model_client.builders import (
    TEST_TIMEOUT_SECONDS,
    build_chat_model_ref,
    build_judge,
)
from tests.model_client.conformance import (
    assert_judge_conforms,
    assert_judge_converts_call_failure,
    assert_judge_converts_timeout,
    assert_judge_reports_truncation,
)
from tests.model_client.failing_transports import (
    ConnectionFailureChatTransport,
    TimeoutChatTransport,
)
from tests.shared_model.factories import build_gen_config, build_model_input


async def test_transport_backed_judge_conforms_to_judge_contract() -> None:
    await assert_judge_conforms(build_judge())


async def test_transport_backed_judge_reports_truncation_as_status() -> None:
    transport = FakeChatTransport(
        replies=[ChatReply(text="끊긴 판", finish_reason="length")]
    )
    await assert_judge_reports_truncation(build_judge(transport))


async def test_transport_backed_judge_converts_timeout() -> None:
    await assert_judge_converts_timeout(build_judge(TimeoutChatTransport()))


async def test_transport_backed_judge_converts_call_failure() -> None:
    await assert_judge_converts_call_failure(
        build_judge(ConnectionFailureChatTransport())
    )


def test_transport_backed_judge_exposes_model_ref() -> None:
    judge = TransportBackedJudge(
        FakeChatTransport(),
        build_chat_model_ref(ModelRole.JUDGE),
        TEST_TIMEOUT_SECONDS,
    )
    assert judge.model_ref.role is ModelRole.JUDGE


async def test_request_judgement_sends_timeout_to_transport() -> None:
    transport = FakeChatTransport(replies=[ChatReply(text="판정")])
    await build_judge(transport).request_judgement(
        build_model_input(), build_gen_config()
    )
    assert transport.received_requests[0].timeout_seconds == TEST_TIMEOUT_SECONDS
