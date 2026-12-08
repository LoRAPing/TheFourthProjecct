from pathlib import Path

import pytest

from kant4.finetune.evaluate.eval_length import (
    apply_eval_length_to_target,
    build_eval_length_record,
    decide_eval_max_total_tokens,
    measure_longest_prompt_length,
)
from kant4.finetune.evaluate.experiment_loader import (
    EvalLengthRecord,
    GenerationConfigRecord,
)
from kant4.finetune.train.chat_tokenization import render_inference_prompt
from tests.finetune.evaluate.run_dir_builders import (
    SAMPLE_TRAINING_MAX_TOTAL_TOKENS,
    build_eval_target,
    build_promptable_qa_record,
)
from tests.finetune.train.fakes import FakeQwenTokenizer

LONG_CONTEXT = "가" * 5000


def build_sample_generation_config(
    tmp_path: Path, include_over_limit_samples: bool = True
) -> GenerationConfigRecord:
    return build_eval_target(
        tmp_path / "run", include_over_limit_samples=include_over_limit_samples
    ).generation_config


@pytest.mark.parametrize("enable_thinking", [True, False])
def test_measure_longest_prompt_length_uses_inference_prompt_of_longest_row(
    enable_thinking: bool,
) -> None:
    tokenizer = FakeQwenTokenizer()
    short_record = build_promptable_qa_record("q1")
    long_record = build_promptable_qa_record("q2", LONG_CONTEXT)
    longest_prompt_length = measure_longest_prompt_length(
        tokenizer, [short_record, long_record], enable_thinking
    )
    expected_length = len(
        render_inference_prompt(tokenizer, long_record, enable_thinking).token_ids
    )
    assert longest_prompt_length == expected_length
    assert tokenizer.received_template_kwargs[-1] == {
        "enable_thinking": enable_thinking
    }


def test_measure_longest_prompt_length_returns_zero_for_no_rows() -> None:
    assert measure_longest_prompt_length(FakeQwenTokenizer(), [], False) == 0


@pytest.mark.parametrize(
    ("longest_prompt_length", "expected_eval_length"),
    [
        (6025, 6025 + 512),
        (3000, SAMPLE_TRAINING_MAX_TOTAL_TOKENS),
        (SAMPLE_TRAINING_MAX_TOTAL_TOKENS - 512, SAMPLE_TRAINING_MAX_TOTAL_TOKENS),
    ],
)
def test_decide_eval_max_total_tokens_follows_soft_training_limit(
    tmp_path: Path, longest_prompt_length: int, expected_eval_length: int
) -> None:
    generation_config = build_sample_generation_config(tmp_path)
    assert (
        decide_eval_max_total_tokens(generation_config, longest_prompt_length)
        == expected_eval_length
    )


def test_decide_eval_max_total_tokens_keeps_hard_training_limit(
    tmp_path: Path,
) -> None:
    generation_config = build_sample_generation_config(
        tmp_path, include_over_limit_samples=False
    )
    assert decide_eval_max_total_tokens(generation_config, 6025) == (
        SAMPLE_TRAINING_MAX_TOTAL_TOKENS
    )


def test_build_eval_length_record_records_eval_length_and_longest_prompt(
    tmp_path: Path,
) -> None:
    tokenizer = FakeQwenTokenizer()
    long_record = build_promptable_qa_record("q2", LONG_CONTEXT)
    longest_prompt_length = len(
        render_inference_prompt(tokenizer, long_record, False).token_ids
    )
    eval_length = build_eval_length_record(
        tokenizer,
        [build_promptable_qa_record("q1"), long_record],
        build_sample_generation_config(tmp_path),
    )
    assert eval_length == EvalLengthRecord(
        eval_max_total_tokens=longest_prompt_length + 512,
        dev_longest_prompt_length=longest_prompt_length,
    )


def test_apply_eval_length_to_target_sets_generation_length_and_record(
    tmp_path: Path,
) -> None:
    target = build_eval_target(tmp_path / "run")
    eval_length = EvalLengthRecord(
        eval_max_total_tokens=6537, dev_longest_prompt_length=6025
    )
    measured_target = apply_eval_length_to_target(target, eval_length)
    assert measured_target.generation_settings.max_total_tokens == 6537
    assert measured_target.generation_config["eval_length"] == eval_length
    assert measured_target.generation_config["training_max_total_tokens"] == (
        SAMPLE_TRAINING_MAX_TOTAL_TOKENS
    )
    assert target.generation_config["eval_length"] is None
    assert target.generation_settings.max_total_tokens == (
        SAMPLE_TRAINING_MAX_TOTAL_TOKENS
    )
