import pytest
from pydantic import SecretStr, ValidationError

from kant4.finetune.evaluate.judge_settings import (
    DEFAULT_JUDGE_MAX_NEW_TOKENS,
    JudgeRunSettings,
    build_judge_gen_config,
    create_run_judge,
)
from kant4.shared_model.errors import InvalidInputError
from kant4.shared_model.types import ModelRole
from kant4.util import ModelEndpointSettings, TransportKind

SAMPLE_BASE_URL = "https://api.openai.invalid"
SAMPLE_TIMEOUT_SECONDS = 90.0


def build_openai_endpoint(
    model_name: str, api_token: SecretStr | None = None
) -> ModelEndpointSettings:
    return ModelEndpointSettings(
        transport=TransportKind.OPENAI,
        base_url=SAMPLE_BASE_URL,
        model_name=model_name,
        timeout_seconds=SAMPLE_TIMEOUT_SECONDS,
        api_token=api_token,
    )


def test_build_judge_gen_config_leaves_temperature_unset_by_default() -> None:
    settings = JudgeRunSettings(endpoint=build_openai_endpoint("judge-a"))
    gen_config = build_judge_gen_config(settings)
    assert gen_config.temperature is None
    assert gen_config.do_sample is False
    assert gen_config.max_new_tokens == DEFAULT_JUDGE_MAX_NEW_TOKENS


def test_build_judge_gen_config_passes_configured_temperature() -> None:
    settings = JudgeRunSettings(
        endpoint=build_openai_endpoint("judge-a"), temperature=0.3, max_new_tokens=100
    )
    gen_config = build_judge_gen_config(settings)
    assert gen_config.temperature == 0.3
    assert gen_config.do_sample is True
    assert gen_config.max_new_tokens == 100


def test_build_judge_gen_config_keeps_zero_temperature_deterministic() -> None:
    settings = JudgeRunSettings(
        endpoint=build_openai_endpoint("judge-a"), temperature=0.0
    )
    gen_config = build_judge_gen_config(settings)
    assert gen_config.temperature == 0.0
    assert gen_config.do_sample is False


@pytest.mark.parametrize("model_name", ["judge-a", "judge-b"])
def test_create_run_judge_records_configured_model_name(model_name: str) -> None:
    settings = JudgeRunSettings(
        endpoint=build_openai_endpoint(model_name, SecretStr("sample-value"))
    )
    judge = create_run_judge(settings)
    assert judge.model_ref.role is ModelRole.JUDGE
    assert judge.model_ref.model_name == model_name


def test_create_run_judge_requires_api_token_for_openai() -> None:
    settings = JudgeRunSettings(endpoint=build_openai_endpoint("judge-a"))
    with pytest.raises(InvalidInputError, match="JUDGE_API_TOKEN"):
        create_run_judge(settings)


def test_judge_run_settings_rejects_negative_temperature() -> None:
    with pytest.raises(ValidationError):
        JudgeRunSettings(endpoint=build_openai_endpoint("judge-a"), temperature=-0.1)
