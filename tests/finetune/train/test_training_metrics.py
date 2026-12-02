import math
from collections.abc import Iterator
from pathlib import Path

from transformers import TrainerControl, TrainerState, TrainingArguments

from kant4.finetune.train.training_metrics import (
    StepMetric,
    StepMetricsCallback,
    build_empty_throughput,
    read_finite_metric,
)


def build_fake_clock(readings: list[float]) -> Iterator[float]:
    return iter(readings)


def test_read_finite_metric_returns_none_for_missing_or_nan() -> None:
    assert read_finite_metric({"loss": 1.5}, "loss") == 1.5
    assert read_finite_metric({"loss": math.nan}, "loss") is None
    assert read_finite_metric({}, "grad_norm") is None


def test_step_metrics_callback_records_steps_and_throughput(tmp_path: Path) -> None:
    clock_readings = build_fake_clock([10.0, 12.0, 15.0])
    callback = StepMetricsCallback(clock=lambda: next(clock_readings))
    arguments = TrainingArguments(output_dir=str(tmp_path))
    control = TrainerControl()

    callback.on_train_begin(arguments, TrainerState(), control)
    callback.on_step_end(
        arguments, TrainerState(global_step=1, num_input_tokens_seen=300), control
    )
    callback.on_log(
        arguments,
        TrainerState(global_step=1),
        control,
        logs={"loss": 2.0, "grad_norm": 0.5, "learning_rate": 1e-4},
    )
    callback.on_step_end(
        arguments, TrainerState(global_step=2, num_input_tokens_seen=500), control
    )
    callback.on_log(
        arguments,
        TrainerState(global_step=2),
        control,
        logs={"loss": math.nan, "grad_norm": 0.25},
    )
    callback.on_log(arguments, TrainerState(global_step=2), control, logs={"x": 1.0})

    assert callback.step_metrics == [
        StepMetric(step=1, seconds=2.0, loss=2.0, grad_norm=0.5),
        StepMetric(step=2, seconds=3.0, loss=None, grad_norm=0.25),
    ]
    assert callback.summarize_throughput() == {
        "measured_training_seconds": 5.0,
        "mean_step_seconds": 2.5,
        "non_padding_tokens": 500,
        "tokens_per_second": 100.0,
    }


def test_step_metrics_callback_without_steps_or_tokens_reports_no_rate(
    tmp_path: Path,
) -> None:
    arguments = TrainingArguments(output_dir=str(tmp_path))
    no_step_callback = StepMetricsCallback(clock=lambda: 1.0)
    no_step_callback.on_train_begin(arguments, TrainerState(), TrainerControl())
    clock_readings = build_fake_clock([0.0, 4.0])
    no_token_callback = StepMetricsCallback(clock=lambda: next(clock_readings))
    no_token_callback.on_train_begin(arguments, TrainerState(), TrainerControl())
    no_token_callback.on_step_end(
        arguments, TrainerState(global_step=1), TrainerControl()
    )

    assert no_step_callback.summarize_throughput() == build_empty_throughput()
    assert no_token_callback.summarize_throughput()["tokens_per_second"] is None
    assert no_token_callback.summarize_throughput()["mean_step_seconds"] == 4.0
