import pytest
from langfuse import MaskOtelSpansResult
from langfuse.types import AttributeValue
from pydantic import SecretStr

from kant4.observability import (
    LangfuseClientInitializationError,
    TraceTextMasker,
)
from kant4.observability.langfuse_sdk import (
    LANGFUSE_TIMEOUT_SECONDS,
    SpanAttributeMasker,
    build_langfuse_trace_client,
)
from kant4.observability.trace_client import ObservationUpdate
from kant4.util import ObservabilitySettings
from tests.observability.builders import build_masking_params, find_only_patch
from tests.observability.fakes import FakeLangfuseHub, SdkCall

PUBLIC_KEY = "pk-lf-public-for-tests"
PRIVATE_KEY = "sk-lf-secret-for-tests"
HOST = "https://trace.invalid"
SENSITIVE_QUESTION = "문의 메일은 user@example.com 입니다"


def build_enabled_settings() -> ObservabilitySettings:
    return ObservabilitySettings(
        enabled=True,
        public_key=SecretStr(PUBLIC_KEY),
        secret_key=SecretStr(PRIVATE_KEY),
        host=HOST,
    )


def mask_attributes(attributes: dict[str, AttributeValue]) -> MaskOtelSpansResult:
    masker = SpanAttributeMasker(TraceTextMasker([PRIVATE_KEY]))
    return masker.mask_span_attributes(params=build_masking_params(attributes))


def find_call_methods(calls: list[SdkCall]) -> list[str]:
    return [call.method for call in calls]


def test_mask_span_attributes_masks_every_string_attribute() -> None:
    result = mask_attributes(
        {
            "langfuse.observation.input": SENSITIVE_QUESTION,
            "langfuse.observation.status_message": f"key={PRIVATE_KEY}",
        }
    )
    patch = find_only_patch(result)
    assert patch.set_attributes["langfuse.observation.input"] == (
        "문의 메일은 [EMAIL] 입니다"
    )
    assert PRIVATE_KEY not in str(
        patch.set_attributes["langfuse.observation.status_message"]
    )


def test_mask_span_attributes_leaves_non_string_attributes_alone() -> None:
    result = mask_attributes({"langfuse.internal.as_root": True, "count": 3})
    assert result.span_patches == {}


def test_mask_span_attributes_patches_only_changed_attributes() -> None:
    result = mask_attributes(
        {"langfuse.observation.input": SENSITIVE_QUESTION, "langfuse.name": "plain"}
    )
    assert set(find_only_patch(result).set_attributes) == {"langfuse.observation.input"}


def test_build_langfuse_trace_client_passes_keys_host_timeout_and_masking_hook(
    fake_langfuse_hub: FakeLangfuseHub,
) -> None:
    build_langfuse_trace_client(build_enabled_settings(), [PRIVATE_KEY])
    arguments = fake_langfuse_hub.clients[0].init_arguments
    assert arguments["public_key"] == PUBLIC_KEY
    assert arguments["secret_key"] == PRIVATE_KEY
    assert arguments["base_url"] == HOST
    assert arguments["timeout"] == LANGFUSE_TIMEOUT_SECONDS
    assert callable(arguments["mask_otel_spans"])


@pytest.mark.parametrize(
    "settings",
    [
        ObservabilitySettings(enabled=True, secret_key=SecretStr(PRIVATE_KEY)),
        ObservabilitySettings(enabled=True, public_key=SecretStr(PUBLIC_KEY)),
        ObservabilitySettings(enabled=True),
    ],
)
def test_build_langfuse_trace_client_rejects_missing_keys(
    fake_langfuse_hub: FakeLangfuseHub, settings: ObservabilitySettings
) -> None:
    with pytest.raises(LangfuseClientInitializationError) as raised:
        build_langfuse_trace_client(settings, [PRIVATE_KEY])
    assert "LANGFUSE_PUBLIC_KEY" in raised.value.message
    assert fake_langfuse_hub.creation_attempts == 0


def test_sdk_client_creates_seeded_trace_id(
    fake_langfuse_hub: FakeLangfuseHub,
) -> None:
    client = build_langfuse_trace_client(build_enabled_settings(), [PRIVATE_KEY])
    assert client.create_trace_id("request-1") == "sdk-trace-request-1"
    assert fake_langfuse_hub.clients[0].calls == [
        SdkCall("create_trace_id", {"seed": "request-1"})
    ]


def test_sdk_client_starts_root_span_in_the_given_trace(
    fake_langfuse_hub: FakeLangfuseHub,
) -> None:
    client = build_langfuse_trace_client(build_enabled_settings(), [PRIVATE_KEY])
    client.start_root_span("trace-1", "qa-query", "질문", {"request_id": "request-1"})
    assert fake_langfuse_hub.clients[0].calls == [
        SdkCall(
            "start_observation",
            {
                "trace_context": {"trace_id": "trace-1"},
                "name": "qa-query",
                "as_type": "span",
                "input": "질문",
                "metadata": {"request_id": "request-1"},
            },
        )
    ]


def test_sdk_observation_starts_child_span_and_generation_under_the_root(
    fake_langfuse_hub: FakeLangfuseHub,
) -> None:
    client = build_langfuse_trace_client(build_enabled_settings(), [PRIVATE_KEY])
    root = client.start_root_span("trace-1", "qa-query", "질문", {})
    root.start_child_span("retrieve", {"k": 3}, {"count": 1})
    root.start_child_generation("generate-answer", [], {"prompt_version": "v1"})
    child_calls = fake_langfuse_hub.clients[0].calls[1:]
    assert find_call_methods(child_calls) == [
        "root/qa-query.start_observation",
        "root/qa-query.start_observation",
    ]
    assert child_calls[0].arguments["as_type"] == "span"
    assert child_calls[1].arguments["as_type"] == "generation"
    assert child_calls[1].arguments["metadata"] == {"prompt_version": "v1"}


def test_sdk_observation_update_sends_plain_dicts_and_known_fields(
    fake_langfuse_hub: FakeLangfuseHub,
) -> None:
    client = build_langfuse_trace_client(build_enabled_settings(), [PRIVATE_KEY])
    root = client.start_root_span("trace-1", "qa-query", "질문", {})
    root.update_observation(
        ObservationUpdate(
            output="답변",
            metadata={"status": "completed"},
            level="ERROR",
            status_message="model_failed",
            model="fake-model",
            usage_details={"input": 1},
        )
    )
    update_call = fake_langfuse_hub.clients[0].calls[-1]
    assert update_call.method == "root/qa-query.update"
    assert update_call.arguments == {
        "output": "답변",
        "metadata": {"status": "completed"},
        "level": "ERROR",
        "status_message": "model_failed",
        "model": "fake-model",
        "usage_details": {"input": 1},
    }
    assert type(update_call.arguments["metadata"]) is dict
    assert type(update_call.arguments["usage_details"]) is dict


def test_sdk_observation_update_keeps_missing_fields_as_none(
    fake_langfuse_hub: FakeLangfuseHub,
) -> None:
    client = build_langfuse_trace_client(build_enabled_settings(), [PRIVATE_KEY])
    root = client.start_root_span("trace-1", "qa-query", "질문", {})
    root.update_observation(ObservationUpdate())
    update_call = fake_langfuse_hub.clients[0].calls[-1]
    assert update_call.arguments == {
        "output": None,
        "metadata": None,
        "level": None,
        "status_message": None,
        "model": None,
        "usage_details": None,
    }


def test_sdk_observation_end_and_client_flush_reach_the_sdk(
    fake_langfuse_hub: FakeLangfuseHub,
) -> None:
    client = build_langfuse_trace_client(build_enabled_settings(), [PRIVATE_KEY])
    root = client.start_root_span("trace-1", "qa-query", "질문", {})
    root.end_observation()
    client.flush_traces()
    assert find_call_methods(fake_langfuse_hub.clients[0].calls) == [
        "start_observation",
        "root/qa-query.end",
        "flush",
    ]
