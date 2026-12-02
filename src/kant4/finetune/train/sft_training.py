import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypedDict

import torch
from datasets import Dataset
from peft import PeftModel
from transformers import (
    DataCollatorForSeq2Seq,
    PreTrainedTokenizerBase,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
from trl.trainer.sft_config import SFTConfig
from trl.trainer.sft_trainer import SFTTrainer

from .batch_verification import CapturedBatch
from .chat_tokenization import IGNORE_LABEL_ID
from .manifests import update_run_manifest
from .oom_search import AttemptOutcome, is_out_of_memory_error
from .sample_selection import PreparedRow
from .settings import (
    TRAIN_SAMPLING_STRATEGY,
    ReportTarget,
    SftRunSettings,
    TrainProfile,
)

CHECKPOINT_DIRNAME = "checkpoints"
CHECKPOINT_NAME_PATTERN = re.compile(rf"{PREFIX_CHECKPOINT_DIR}-(\d+)")
REQUIRED_CHECKPOINT_FILES = (
    "adapter_model.safetensors",
    "adapter_config.json",
    "optimizer.pt",
    "scheduler.pt",
    "trainer_state.json",
    "rng_state.pth",
)
LOGGING_STEPS = 1
ERROR_SUMMARY_MAX_CHARACTERS = 500
LOGGED_TRAINING_METRICS = ("loss", "grad_norm")


class RecordingSeq2SeqCollator:
    def __init__(self, padding_collator: DataCollatorForSeq2Seq) -> None:
        self.padding_collator = padding_collator
        self.captured_batch: CapturedBatch | None = None

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        collated_batch: dict[str, torch.Tensor] = dict(self.padding_collator(features))
        if self.captured_batch is None:
            self.captured_batch = CapturedBatch(
                input_ids=_convert_tensor_rows(collated_batch["input_ids"]),
                attention_mask=_convert_tensor_rows(collated_batch["attention_mask"]),
                labels=_convert_tensor_rows(collated_batch["labels"]),
            )
        return collated_batch


def _convert_tensor_rows(tensor: torch.Tensor) -> list[list[int]]:
    return [[int(token_value) for token_value in row] for row in tensor.tolist()]


class StopAfterCheckpointCallback(TrainerCallback):
    def __init__(self, stop_step: int) -> None:
        self.stop_step = stop_step

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        if state.global_step >= self.stop_step:
            control.should_training_stop = True


class TrainingProgressCallback(TrainerCallback):
    def __init__(self, run_manifest_path: str | Path) -> None:
        self.run_manifest_path = Path(run_manifest_path)
        self.last_finite_loss: float | None = None

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: Mapping[str, float] | None = None,
        **kwargs: object,
    ) -> None:
        loss_value = (logs or {}).get("loss")
        if loss_value is not None:
            # print(
            #     f"optimizer step {state.global_step}/{state.max_steps}  "
            #     f"loss {loss_value:.4f}"
            # )
            if math.isfinite(loss_value):
                self.last_finite_loss = float(loss_value)

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        manifest_changes: dict[str, str | int | float | None] = {
            "status": "running",
            "training_steps": state.global_step,
            "final_loss": self.last_finite_loss,
        }
        if args.output_dir is not None:
            checkpoint_path = (
                Path(args.output_dir) / f"{PREFIX_CHECKPOINT_DIR}-{state.global_step}"
            )
            if checkpoint_path.is_dir():
                manifest_changes["checkpoint_path"] = str(checkpoint_path)
        update_run_manifest(self.run_manifest_path, manifest_changes)


class ResumableTrainer(Protocol):
    @property
    def state(self) -> TrainerState: ...

    def train(self, resume_from_checkpoint: str | None = ...) -> object: ...


@dataclass(frozen=True)
class SftTrainerParts:
    model: PeftModel
    tokenizer: PreTrainedTokenizerBase
    ordered_rows: Sequence[PreparedRow]
    collator: RecordingSeq2SeqCollator
    callbacks: Sequence[TrainerCallback]
    training_max_length: int


@dataclass(frozen=True)
class SftTrainerOptions:
    report_to: ReportTarget = "none"
    run_name: str | None = None
    save_checkpoints: bool = True
    count_non_padding_tokens: bool = False


SMOKE_TRAINER_OPTIONS = SftTrainerOptions()


class TrainingOutcome(TypedDict):
    outcome: AttemptOutcome
    global_step: int
    final_loss: float | None
    first_step_passed: bool
    training_time_seconds: float
    error_summary: str | None


def build_recording_collator(
    tokenizer: PreTrainedTokenizerBase,
) -> RecordingSeq2SeqCollator:
    return RecordingSeq2SeqCollator(
        DataCollatorForSeq2Seq(
            tokenizer=tokenizer, padding="longest", label_pad_token_id=IGNORE_LABEL_ID
        )
    )


def build_sft_config(
    settings: SftRunSettings,
    profile: TrainProfile,
    checkpoint_dir: str | Path,
    training_max_length: int,
    trainer_options: SftTrainerOptions = SMOKE_TRAINER_OPTIONS,
) -> SFTConfig:
    return SFTConfig(
        output_dir=str(checkpoint_dir),
        run_name=trainer_options.run_name,
        per_device_train_batch_size=profile.micro_batch_size,
        gradient_accumulation_steps=profile.gradient_accumulation_steps,
        learning_rate=settings.learning_rate,
        max_steps=settings.total_steps,
        logging_steps=LOGGING_STEPS,
        logging_nan_inf_filter=False,
        save_strategy="steps" if trainer_options.save_checkpoints else "no",
        save_steps=settings.save_steps,
        bf16=settings.bf16,
        fp16=False,
        optim=settings.optimizer,
        seed=settings.seed,
        data_seed=settings.data_seed,
        train_sampling_strategy=TRAIN_SAMPLING_STRATEGY,
        report_to=trainer_options.report_to,
        include_num_input_tokens_seen=(
            "non_padding" if trainer_options.count_non_padding_tokens else "no"
        ),
        max_length=training_max_length,
        packing=False,
        padding_free=False,
        dataset_kwargs={"skip_prepare_dataset": True},
        remove_unused_columns=False,
        gradient_checkpointing=True,
        save_only_model=False,
    )


def build_training_dataset(ordered_rows: Sequence[PreparedRow]) -> Dataset:
    return Dataset.from_list(
        [
            {
                "input_ids": prepared_row.example.input_ids,
                "attention_mask": prepared_row.example.attention_mask,
                "labels": prepared_row.example.labels,
            }
            for prepared_row in ordered_rows
        ]
    )


def build_sft_trainer(
    trainer_parts: SftTrainerParts,
    settings: SftRunSettings,
    profile: TrainProfile,
    checkpoint_dir: str | Path,
    trainer_options: SftTrainerOptions = SMOKE_TRAINER_OPTIONS,
) -> SFTTrainer:
    return SFTTrainer(
        model=trainer_parts.model,
        args=build_sft_config(
            settings,
            profile,
            checkpoint_dir,
            trainer_parts.training_max_length,
            trainer_options,
        ),
        data_collator=trainer_parts.collator,
        train_dataset=build_training_dataset(trainer_parts.ordered_rows),
        processing_class=trainer_parts.tokenizer,
        callbacks=list(trainer_parts.callbacks),
    )


def summarize_exception(error: BaseException) -> str:
    message_lines = str(error).strip().splitlines()
    first_line = message_lines[0] if message_lines else ""
    return f"{type(error).__name__}: {first_line}"[:ERROR_SUMMARY_MAX_CHARACTERS]


def find_last_finite_loss(log_history: Sequence[Mapping[str, object]]) -> float | None:
    for log_entry in reversed(log_history):
        loss_value = log_entry.get("loss")
        if isinstance(loss_value, int | float) and math.isfinite(loss_value):
            return float(loss_value)
    return None


def _is_non_finite_number(metric_value: object) -> bool:
    return isinstance(metric_value, int | float) and not math.isfinite(metric_value)


def find_non_finite_metric_steps(
    log_history: Sequence[Mapping[str, object]],
) -> list[int | None]:
    return [
        logged_step if isinstance(logged_step := log_entry.get("step"), int) else None
        for log_entry in log_history
        if any(
            _is_non_finite_number(log_entry.get(metric_name))
            for metric_name in LOGGED_TRAINING_METRICS
        )
    ]


def _describe_training_shortfall(
    state: TrainerState, expected_global_step: int
) -> str | None:
    non_finite_steps = find_non_finite_metric_steps(state.log_history)
    if non_finite_steps:
        return (
            "non_finite_metric: loss 또는 grad_norm 이 NaN/Inf 인 "
            f"step {non_finite_steps}"
        )
    if find_last_finite_loss(state.log_history) is None:
        return "no_finite_loss: 기록된 유한 loss 가 없다"
    if state.global_step < expected_global_step:
        return (
            f"step_shortfall: global_step {state.global_step} "
            f"< 기대 {expected_global_step}"
        )
    return None


def run_trainer(
    build_trainer: Callable[[], ResumableTrainer],
    resume_checkpoint: str | None,
    expected_global_step: int,
) -> TrainingOutcome:
    started_at = time.perf_counter()
    trainer: ResumableTrainer | None = None
    oom_summary: str | None = None
    try:
        trainer = build_trainer()
        trainer.train(resume_from_checkpoint=resume_checkpoint)
    except RuntimeError as error:
        if not is_out_of_memory_error(error):
            if trainer is not None:
                error.add_note(
                    f"학습 중단 위치: global_step={trainer.state.global_step}"
                )
            raise
        oom_summary = summarize_exception(error)
    state = TrainerState() if trainer is None else trainer.state
    shortfall = _describe_training_shortfall(state, expected_global_step)
    final_loss = find_last_finite_loss(state.log_history)
    outcome: AttemptOutcome = "passed"
    if oom_summary is not None:
        outcome = "oom"
    elif shortfall is not None:
        outcome = "failed"
    return TrainingOutcome(
        outcome=outcome,
        global_step=state.global_step,
        final_loss=final_loss,
        first_step_passed=state.global_step >= 1 and final_loss is not None,
        training_time_seconds=round(time.perf_counter() - started_at, 3),
        error_summary=oom_summary or shortfall,
    )


@dataclass(frozen=True)
class CheckpointSelection:
    checkpoint_path: str | None
    skipped_incomplete_checkpoints: list[str]


def _list_checkpoints_newest_first(checkpoint_dir: str | Path) -> list[str]:
    checkpoint_root = Path(checkpoint_dir)
    if not checkpoint_root.is_dir():
        return []
    checkpoints_by_step = {
        int(name_match.group(1)): checkpoint_path
        for checkpoint_path in checkpoint_root.iterdir()
        if checkpoint_path.is_dir()
        and (name_match := CHECKPOINT_NAME_PATTERN.fullmatch(checkpoint_path.name))
    }
    return [
        str(checkpoints_by_step[step])
        for step in sorted(checkpoints_by_step, reverse=True)
    ]


def find_latest_checkpoint(checkpoint_dir: str | Path) -> str | None:
    checkpoints = _list_checkpoints_newest_first(checkpoint_dir)
    return checkpoints[0] if checkpoints else None


def find_latest_complete_checkpoint(checkpoint_dir: str | Path) -> CheckpointSelection:
    skipped_checkpoints: list[str] = []
    for checkpoint_path in _list_checkpoints_newest_first(checkpoint_dir):
        if not find_missing_checkpoint_files(checkpoint_path):
            return CheckpointSelection(checkpoint_path, skipped_checkpoints)
        skipped_checkpoints.append(checkpoint_path)
    return CheckpointSelection(None, skipped_checkpoints)


def find_missing_checkpoint_files(checkpoint_path: str | Path) -> list[str]:
    return [
        required_filename
        for required_filename in REQUIRED_CHECKPOINT_FILES
        if not (Path(checkpoint_path) / required_filename).is_file()
    ]
