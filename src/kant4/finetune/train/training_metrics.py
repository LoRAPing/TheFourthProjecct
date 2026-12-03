"""학습 콜백에서 스텝별 loss·grad norm·시간을 모으고,
패딩을 제외한 토큰 수로 처리량을 계산"""

import math
import time
from collections.abc import Callable, Mapping
from typing import TypedDict

from transformers import (
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

COMPARISON_PEAK_VRAM_BASIS = (
    "torch.cuda.reset_peak_memory_stats right after model load, "
    "max_memory_allocated / max_memory_reserved read after trainer.train returns"
)
LOAD_OOM_PEAK_VRAM_BASIS = (
    "torch.cuda.reset_peak_memory_stats right before model load, "
    "read after model load OOM"
)
TRAINING_TIME_BASIS = (
    "time.perf_counter from on_train_begin to the last on_step_end, "
    "checkpoint saving off"
)
TOKENS_PER_SECOND_BASIS = (
    "TrainerState.num_input_tokens_seen with "
    "include_num_input_tokens_seen='non_padding' (attention_mask sum) "
    "at the last on_step_end / measured training seconds"
)
SECONDS_DIGITS = 3
TOKENS_PER_SECOND_DIGITS = 1


class StepMetric(TypedDict):
    step: int
    seconds: float
    loss: float | None
    grad_norm: float | None


class TrainingThroughput(TypedDict):
    measured_training_seconds: float | None
    mean_step_seconds: float | None
    non_padding_tokens: int
    tokens_per_second: float | None


def build_empty_throughput() -> TrainingThroughput:
    return TrainingThroughput(
        measured_training_seconds=None,
        mean_step_seconds=None,
        non_padding_tokens=0,
        tokens_per_second=None,
    )


def read_finite_metric(logs: Mapping[str, float], metric_name: str) -> float | None:
    metric_value = logs.get(metric_name)
    if metric_value is None or not math.isfinite(metric_value):
        return None
    return float(metric_value)


class StepMetricsCallback(TrainerCallback):
    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self.clock = clock
        self.train_started_at: float | None = None
        self.last_step_ended_at: float | None = None
        self.non_padding_tokens = 0
        self.step_metrics: list[StepMetric] = []

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        self.train_started_at = self.clock()
        self.last_step_ended_at = self.train_started_at

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        step_ended_at = self.clock()
        step_started_at = (
            step_ended_at
            if self.last_step_ended_at is None
            else self.last_step_ended_at
        )
        self.step_metrics.append(
            StepMetric(
                step=state.global_step,
                seconds=round(step_ended_at - step_started_at, SECONDS_DIGITS),
                loss=None,
                grad_norm=None,
            )
        )
        self.last_step_ended_at = step_ended_at
        self.non_padding_tokens = state.num_input_tokens_seen

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: Mapping[str, float] | None = None,
        **kwargs: object,
    ) -> None:
        if not logs or "loss" not in logs or not self.step_metrics:
            return
        latest_step = self.step_metrics[-1]
        if latest_step["step"] != state.global_step:
            return
        latest_step["loss"] = read_finite_metric(logs, "loss")
        latest_step["grad_norm"] = read_finite_metric(logs, "grad_norm")

    def summarize_throughput(self) -> TrainingThroughput:
        if (
            self.train_started_at is None
            or self.last_step_ended_at is None
            or not self.step_metrics
        ):
            return build_empty_throughput()
        measured_seconds = self.last_step_ended_at - self.train_started_at
        has_measurement = measured_seconds > 0 and self.non_padding_tokens > 0
        return TrainingThroughput(
            measured_training_seconds=round(measured_seconds, SECONDS_DIGITS),
            mean_step_seconds=round(
                measured_seconds / len(self.step_metrics), SECONDS_DIGITS
            ),
            non_padding_tokens=self.non_padding_tokens,
            tokens_per_second=(
                round(
                    self.non_padding_tokens / measured_seconds,
                    TOKENS_PER_SECOND_DIGITS,
                )
                if has_measurement
                else None
            ),
        )
