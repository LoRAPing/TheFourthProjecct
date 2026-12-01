import pytest
from pydantic import ValidationError

from kant4.shared_model.types import (
    ChatMessage,
    GenConfig,
    ModelRef,
    ModelResponse,
    ModelRole,
    TokenUsage,
)
from tests.shared_model.factories import (
    build_gen_config,
    build_model_input,
    build_model_ref,
)


def test_model_role_enumerates_expected_values() -> None:
    assert [role.value for role in ModelRole] == ["base", "tuned", "judge"]


def test_model_ref_defaults_optional_fields_to_none() -> None:
    model_ref = build_model_ref()
    assert model_ref.base_model_id is None
    assert model_ref.adapter_commit_sha is None


def test_model_ref_rejects_unknown_role() -> None:
    with pytest.raises(ValidationError):
        ModelRef.model_validate({"role": "unknown", "model_name": "fake-model"})


def test_gen_config_requires_explicit_sampling_choice() -> None:
    with pytest.raises(ValidationError):
        GenConfig.model_validate({"max_new_tokens": 8})


def test_gen_config_requires_explicit_max_new_tokens() -> None:
    with pytest.raises(ValidationError):
        GenConfig.model_validate({"do_sample": False})


def test_gen_config_rejects_max_new_tokens_below_one() -> None:
    with pytest.raises(ValidationError):
        GenConfig(do_sample=False, max_new_tokens=0)


def test_gen_config_defaults_temperature_and_stop_tokens() -> None:
    gen_config = build_gen_config()
    assert gen_config.temperature is None
    assert gen_config.stop_tokens == []


def test_gen_config_does_not_share_default_stop_tokens() -> None:
    assert build_gen_config().stop_tokens is not build_gen_config().stop_tokens


def test_chat_message_rejects_unknown_role() -> None:
    with pytest.raises(ValidationError):
        ChatMessage.model_validate({"role": "tool", "content": "내용"})


@pytest.mark.parametrize("role", ["system", "user", "assistant"])
def test_chat_message_accepts_known_role(role: str) -> None:
    assert ChatMessage.model_validate({"role": role, "content": "내용"}).role == role


def test_model_input_defaults_token_count_to_none() -> None:
    assert build_model_input().token_count is None


def test_token_usage_defaults_counts_to_none() -> None:
    usage = TokenUsage()
    assert usage.input_tokens is None
    assert usage.output_tokens is None


@pytest.mark.parametrize("status", ["completed", "truncated"])
def test_model_response_accepts_known_status(status: str) -> None:
    response = ModelResponse.model_validate({"text": "응답", "status": status})
    assert response.status == status
    assert response.latency_ms is None
    assert response.token_usage is None


def test_model_response_rejects_unknown_status() -> None:
    with pytest.raises(ValidationError):
        ModelResponse.model_validate({"text": "응답", "status": "failed"})
