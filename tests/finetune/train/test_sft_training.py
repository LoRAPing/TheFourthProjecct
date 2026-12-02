import dataclasses
import math
from pathlib import Path

import pytest
from transformers import (
    PreTrainedTokenizerFast,
    TrainerControl,
    TrainerState,
    TrainingArguments,
    training_args,
)

from kant4.finetune.train import sft_training
from kant4.finetune.train.chat_tokenization import TrainingExample
from kant4.finetune.train.jsonl_source import QaRecord
from kant4.finetune.train.manifests import read_run_manifest
from kant4.finetune.train.sample_selection import PreparedRow
from kant4.finetune.train.session_check import SessionReport
from kant4.finetune.train.settings import SftRunSettings, build_indexed_profile_choice
from kant4.finetune.train.sft_training import (
    REQUIRED_CHECKPOINT_FILES,
    SftTrainerOptions,
    StopAfterCheckpointCallback,
    TrainingProgressCallback,
    build_recording_collator,
    build_sft_config,
    build_training_dataset,
    find_last_finite_loss,
    find_latest_checkpoint,
    find_missing_checkpoint_files,
    run_trainer,
    summarize_exception,
)
from kant4.finetune.train.smoke_pipeline import prepare_training_data, start_run
from tests.finetune.train.fakes import FakeQwenTokenizer
from tests.finetune.train.stack_builders import TINY_PAD_TOKEN, read_token_id


def build_prepared_row(
    row_number: int, input_ids: list[int], prompt_length: int
) -> PreparedRow:
    labels = [-100] * prompt_length + input_ids[prompt_length:]
    example = TrainingExample(input_ids, [1] * len(input_ids), labels, prompt_length)
    return PreparedRow(row_number, QaRecord("c", "q", "a", None, None), example)


class FakeTrainer:
    def __init__(
        self,
        train_error: Exception | None = None,
        global_step: int = 2,
        log_history: list[dict[str, float]] | None = None,
    ) -> None:
        self.train_error = train_error
        self.state = TrainerState(
            global_step=global_step, log_history=log_history or []
        )
        self.resume_checkpoints: list[str | None] = []

    def train(self, resume_from_checkpoint: str | None = None) -> None:
        self.resume_checkpoints.append(resume_from_checkpoint)
        if self.train_error is not None:
            raise self.train_error


@pytest.fixture
def training_arguments(tmp_path: Path) -> TrainingArguments:
    return TrainingArguments(output_dir=str(tmp_path / "checkpoints"))


def test_recording_collator_keeps_first_padded_batch(
    tiny_chat_tokenizer: PreTrainedTokenizerFast,
) -> None:
    collator = build_recording_collator(tiny_chat_tokenizer)
    pad_id = read_token_id(tiny_chat_tokenizer, TINY_PAD_TOKEN)
    first_features = [
        {"input_ids": [7, 8, 9], "attention_mask": [1, 1, 1], "labels": [-100, 8, 9]},
        {"input_ids": [7, 8], "attention_mask": [1, 1], "labels": [-100, 8]},
    ]

    collator(first_features)
    collator([{"input_ids": [5], "attention_mask": [1], "labels": [5]}])

    assert collator.captured_batch == {
        "input_ids": [[7, 8, 9], [7, 8, pad_id]],
        "attention_mask": [[1, 1, 1], [1, 1, 0]],
        "labels": [[-100, 8, 9], [-100, 8, -100]],
    }


def test_stop_after_checkpoint_callback_stops_at_stop_step(
    training_arguments: TrainingArguments,
) -> None:
    callback = StopAfterCheckpointCallback(stop_step=2)
    control = TrainerControl()

    callback.on_save(training_arguments, TrainerState(global_step=1), control)
    stopped_before_step = control.should_training_stop
    callback.on_save(training_arguments, TrainerState(global_step=2), control)

    assert (stopped_before_step, control.should_training_stop) == (False, True)


def test_training_progress_callback_records_loss_and_checkpoint(
    smoke_settings: SftRunSettings,
    fake_tokenizer: FakeQwenTokenizer,
    session_report_stub: SessionReport,
) -> None:
    prepared = prepare_training_data(smoke_settings, fake_tokenizer)
    run_paths = start_run(
        smoke_settings,
        prepared,
        build_indexed_profile_choice(0, None),
        session_report_stub,
    )
    (run_paths.checkpoint_dir / "checkpoint-2").mkdir(parents=True)
    callback = TrainingProgressCallback(run_paths.run_manifest_path)
    state = TrainerState(global_step=2, max_steps=3)
    arguments = TrainingArguments(output_dir=str(run_paths.checkpoint_dir))

    callback.on_log(arguments, state, TrainerControl(), logs={"loss": 1.25})
    callback.on_log(arguments, state, TrainerControl(), logs={"loss": math.nan})
    callback.on_save(arguments, state, TrainerControl())

    run_manifest = read_run_manifest(run_paths.run_manifest_path)
    assert (
        run_manifest["status"],
        run_manifest["training_steps"],
        run_manifest["final_loss"],
    ) == (
        "running",
        2,
        1.25,
    )
    assert run_manifest["checkpoint_path"] == str(
        run_paths.checkpoint_dir / "checkpoint-2"
    )


def test_build_sft_config_sets_trl_fields(
    monkeypatch: pytest.MonkeyPatch, sft_settings: SftRunSettings, tmp_path: Path
) -> None:
    monkeypatch.setattr(training_args, "is_torch_bf16_gpu_available", lambda: True)
    profile = build_indexed_profile_choice(1, None).profile

    sft_config = build_sft_config(sft_settings, profile, tmp_path / "checkpoints")

    assert (
        sft_config.per_device_train_batch_size,
        sft_config.gradient_accumulation_steps,
    ) == (
        4,
        4,
    )
    assert (sft_config.max_steps, sft_config.save_steps, sft_config.logging_steps) == (
        3,
        2,
        1,
    )
    assert (sft_config.bf16, sft_config.fp16, sft_config.optim) == (
        True,
        False,
        "adamw_8bit",
    )
    assert sft_config.train_sampling_strategy == "sequential"
    assert (sft_config.seed, sft_config.data_seed) == (3407, 3407)
    assert (sft_config.max_length, sft_config.packing, sft_config.padding_free) == (
        2048,
        False,
        False,
    )
    assert sft_config.dataset_kwargs == {"skip_prepare_dataset": True}
    assert sft_config.remove_unused_columns is False
    assert sft_config.gradient_checkpointing is True
    assert sft_config.save_only_model is False
    assert sft_config.report_to in ("none", [])
    assert sft_config.include_num_input_tokens_seen == "no"


def test_build_sft_config_applies_comparison_trainer_options(
    sft_settings: SftRunSettings, tmp_path: Path
) -> None:
    profile = build_indexed_profile_choice(1, None).profile
    comparison_options = SftTrainerOptions(
        report_to="wandb",
        run_name="qlora-sft-adamw_torch-run",
        save_checkpoints=False,
        count_non_padding_tokens=True,
    )

    sft_config = build_sft_config(
        dataclasses.replace(sft_settings, bf16=False),
        profile,
        tmp_path / "checkpoints",
        comparison_options,
    )

    assert sft_config.report_to == ["wandb"]
    assert sft_config.run_name == "qlora-sft-adamw_torch-run"
    assert sft_config.save_strategy == "no"
    assert sft_config.include_num_input_tokens_seen == "non_padding"


def test_build_training_dataset_keeps_only_token_columns_in_order() -> None:
    ordered_rows = [
        build_prepared_row(5, [1, 2, 3], 1),
        build_prepared_row(2, [4, 5], 1),
    ]

    dataset = build_training_dataset(ordered_rows)

    assert dataset.column_names == ["input_ids", "attention_mask", "labels"]
    assert dataset["input_ids"] == [[1, 2, 3], [4, 5]]
    assert dataset["labels"][0] == [-100, 2, 3]


def test_run_trainer_returns_oom_outcome_as_plain_values() -> None:
    trainer = FakeTrainer(
        train_error=RuntimeError("CUDA out of memory. Tried to allocate 2 GiB\ndetail"),
        global_step=0,
    )

    outcome = run_trainer(trainer, None)

    assert outcome["outcome"] == "oom"
    assert (
        outcome["error_summary"]
        == "RuntimeError: CUDA out of memory. Tried to allocate 2 GiB"
    )
    assert outcome["first_step_passed"] is False


def test_run_trainer_reraises_other_errors_with_step_note() -> None:
    trainer = FakeTrainer(train_error=RuntimeError("shape mismatch"), global_step=1)

    with pytest.raises(RuntimeError, match="shape mismatch") as raised:
        run_trainer(trainer, "checkpoint-2")

    assert "global_step=1" in raised.value.__notes__[0]
    assert trainer.resume_checkpoints == ["checkpoint-2"]


def test_run_trainer_passes_after_finite_loss() -> None:
    trainer = FakeTrainer(
        global_step=2, log_history=[{"loss": 2.0}, {"loss": 1.5}, {"train": 1}]
    )

    outcome = run_trainer(trainer, None)

    assert (outcome["outcome"], outcome["global_step"], outcome["final_loss"]) == (
        "passed",
        2,
        1.5,
    )
    assert outcome["first_step_passed"] is True


def test_run_trainer_fails_without_finite_loss() -> None:
    assert (
        run_trainer(FakeTrainer(log_history=[{"loss": math.nan}]), None)["outcome"]
        == "failed"
    )


def test_find_last_finite_loss_skips_nan_and_missing() -> None:
    assert (
        find_last_finite_loss([{"loss": 1.0}, {"loss": math.inf}, {"epoch": 1.0}])
        == 1.0
    )
    assert find_last_finite_loss([]) is None


def test_find_latest_checkpoint_uses_highest_step_and_reports_missing_files(
    tmp_path: Path,
) -> None:
    for checkpoint_name in ("checkpoint-2", "checkpoint-10", "checkpoint-x"):
        (tmp_path / checkpoint_name).mkdir()
    for required_filename in REQUIRED_CHECKPOINT_FILES[:-1]:
        (tmp_path / "checkpoint-10" / required_filename).write_text(
            "x", encoding="utf-8"
        )

    latest_checkpoint = find_latest_checkpoint(tmp_path)

    assert latest_checkpoint == str(tmp_path / "checkpoint-10")
    assert latest_checkpoint is not None
    assert find_missing_checkpoint_files(latest_checkpoint) == ["rng_state.pth"]
    assert find_latest_checkpoint(tmp_path / "absent") is None


def test_summarize_exception_keeps_type_and_first_line() -> None:
    assert summarize_exception(ValueError("first\nsecond")) == "ValueError: first"
    assert (
        len(summarize_exception(ValueError("x" * 900)))
        == sft_training.ERROR_SUMMARY_MAX_CHARACTERS
    )
