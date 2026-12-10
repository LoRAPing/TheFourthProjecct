from collections.abc import Callable

import pytest
from pydantic import SecretStr

from kant4.finetune.evaluate.eval_settings import (
    EvalRunSettings,
    build_judge_run_settings,
)
from kant4.util import TransportKind

SAMPLE_BASE_URL = "https://api.openai.invalid"


def build_settings(
    run_dirs: tuple[str, ...] = ("run",),
    judge_model_name: str = "judge-model",
    eval_dirname: str = "evaluation/dev",
    max_eval_rows: int | None = None,
    judge_max_concurrency: int = 1,
) -> EvalRunSettings:
    return EvalRunSettings(
        dev_path="dev.jsonl",
        run_dirs=run_dirs,
        judge_base_url=SAMPLE_BASE_URL,
        judge_model_name=judge_model_name,
        judge_temperature=0.0,
        judge_max_new_tokens=100,
        eval_dirname=eval_dirname,
        max_eval_rows=max_eval_rows,
        judge_max_concurrency=judge_max_concurrency,
    )


@pytest.mark.parametrize(
    "build_invalid_settings",
    [
        lambda: build_settings(run_dirs=()),
        lambda: build_settings(max_eval_rows=0),
        lambda: build_settings(judge_max_concurrency=0),
        lambda: build_settings(eval_dirname="/abs/dev"),
        lambda: build_settings(eval_dirname="../dev"),
        lambda: build_settings(eval_dirname=" "),
    ],
)
def test_eval_run_settings_rejects_invalid_values(
    build_invalid_settings: Callable[[], EvalRunSettings],
) -> None:
    with pytest.raises(ValueError):
        build_invalid_settings()


def test_build_judge_run_settings_maps_judge_fields() -> None:
    judge_settings = build_judge_run_settings(
        build_settings(), SecretStr("sample-value")
    )
    assert judge_settings.endpoint.transport is TransportKind.OPENAI
    assert judge_settings.endpoint.model_name == "judge-model"
    assert judge_settings.endpoint.base_url == SAMPLE_BASE_URL
    assert judge_settings.max_new_tokens == 100
    assert judge_settings.temperature == 0.0


def test_build_judge_run_settings_rejects_empty_model_name() -> None:
    with pytest.raises(ValueError, match="judge_model_name"):
        build_judge_run_settings(build_settings(judge_model_name=""), None)
