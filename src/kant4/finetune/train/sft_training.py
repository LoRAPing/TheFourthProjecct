import math
import re
import time
from collections.abc import Mapping, Sequence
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
        max_length=settings.max_total_tokens,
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
        args=build_sft_config(settings, profile, checkpoint_dir, trainer_options),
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


def _decide_training_outcome(
    error_summary: str | None, first_step_passed: bool
) -> AttemptOutcome:
    if error_summary is not None:
        return "oom"
    return "passed" if first_step_passed else "failed"


def run_trainer(
    trainer: ResumableTrainer, resume_checkpoint: str | None
) -> TrainingOutcome:
    started_at = time.perf_counter()
    error_summary: str | None = None
    try:
        trainer.train(resume_from_checkpoint=resume_checkpoint)
    except RuntimeError as error:
        if not is_out_of_memory_error(error):
            error.add_note(f"학습 중단 위치: global_step={trainer.state.global_step}")
            raise
        error_summary = summarize_exception(error)
    final_loss = find_last_finite_loss(trainer.state.log_history)
    first_step_passed = trainer.state.global_step >= 1 and final_loss is not None
    return TrainingOutcome(
        outcome=_decide_training_outcome(error_summary, first_step_passed),
        global_step=trainer.state.global_step,
        final_loss=final_loss,
        first_step_passed=first_step_passed,
        training_time_seconds=round(time.perf_counter() - started_at, 3),
        error_summary=error_summary,
    )


def find_latest_checkpoint(checkpoint_dir: str | Path) -> str | None:
    checkpoint_root = Path(checkpoint_dir)
    if not checkpoint_root.is_dir():
        return None
    checkpoints_by_step = {
        int(name_match.group(1)): checkpoint_path
        for checkpoint_path in checkpoint_root.iterdir()
        if checkpoint_path.is_dir()
        and (name_match := CHECKPOINT_NAME_PATTERN.fullmatch(checkpoint_path.name))
    }
    if not checkpoints_by_step:
        return None
    return str(checkpoints_by_step[max(checkpoints_by_step)])


def find_missing_checkpoint_files(checkpoint_path: str | Path) -> list[str]:
    return [
        required_filename
        for required_filename in REQUIRED_CHECKPOINT_FILES
        if not (Path(checkpoint_path) / required_filename).is_file()
    ]
