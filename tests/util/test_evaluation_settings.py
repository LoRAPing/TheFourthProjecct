import pytest

from kant4.util import (
    EvaluationSettings,
    RagasExtraMetric,
    SettingsError,
    load_evaluation_settings,
)

SAMPLE_TIMEOUT_SECONDS = 12.5
SAMPLE_CONCURRENCY = 8
SAMPLE_MAX_TOKENS = 4096
SAMPLE_ATTEMPTS = 3
DEFAULT_MAX_TOKENS = 2048


def test_load_evaluation_settings_without_variables_returns_defaults() -> None:
    settings = load_evaluation_settings({})

    assert settings == EvaluationSettings()
    assert settings.model_name == "gpt-6-luna"
    assert settings.max_tokens == DEFAULT_MAX_TOKENS
    assert settings.ragas_extra == frozenset({RagasExtraMetric.ANSWER_RELEVANCY})


def test_load_evaluation_settings_reads_every_variable() -> None:
    settings = load_evaluation_settings(
        {
            "EVAL_MODEL": "sample-eval-model",
            "EVAL_TIMEOUT_S": str(SAMPLE_TIMEOUT_SECONDS),
            "EVAL_MAX_CONCURRENCY": str(SAMPLE_CONCURRENCY),
            "EVAL_MAX_TOKENS": str(SAMPLE_MAX_TOKENS),
            "EVAL_JUDGE_ATTEMPTS": str(SAMPLE_ATTEMPTS),
            "EVAL_RAGAS_EXTRA": "context_recall, Context_Precision",
        }
    )

    assert settings.model_name == "sample-eval-model"
    assert settings.timeout_seconds == SAMPLE_TIMEOUT_SECONDS
    assert settings.max_concurrency == SAMPLE_CONCURRENCY
    assert settings.max_tokens == SAMPLE_MAX_TOKENS
    assert settings.judge_attempts == SAMPLE_ATTEMPTS
    assert settings.ragas_extra == frozenset(
        {RagasExtraMetric.CONTEXT_RECALL, RagasExtraMetric.CONTEXT_PRECISION}
    )


def test_load_evaluation_settings_treats_blank_values_as_defaults() -> None:
    settings = load_evaluation_settings(
        {"EVAL_MODEL": " ", "EVAL_MAX_CONCURRENCY": "", "EVAL_TIMEOUT_S": " "}
    )

    assert settings == EvaluationSettings()


def test_load_evaluation_settings_turns_extra_metrics_off_with_blank_value() -> None:
    settings = load_evaluation_settings({"EVAL_RAGAS_EXTRA": ""})

    assert settings.ragas_extra == frozenset()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("EVAL_TIMEOUT_S", "0"),
        ("EVAL_TIMEOUT_S", "fast"),
        ("EVAL_MAX_CONCURRENCY", "0"),
        ("EVAL_MAX_CONCURRENCY", "2.5"),
        ("EVAL_MAX_TOKENS", "255"),
        ("EVAL_JUDGE_ATTEMPTS", "0"),
        ("EVAL_RAGAS_EXTRA", "faithfulness"),
        ("EVAL_RAGAS_EXTRA", "answer_relevancy,unknown"),
    ],
)
def test_load_evaluation_settings_rejects_invalid_value(name: str, value: str) -> None:
    with pytest.raises(SettingsError) as error_info:
        load_evaluation_settings({name: value})

    assert error_info.value.variable_name == name
