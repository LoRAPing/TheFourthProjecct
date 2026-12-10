import json
from collections.abc import Mapping
from pathlib import Path

import pytest
from transformers import TrainerControl, TrainerState, TrainingArguments

from kant4.finetune.train.training_log import (
    TRAINER_END_LOG_SOURCE,
    TrainerEndLogCallback,
    TrainingLogEntry,
    build_training_log,
    extract_training_log_entries,
    reaches_final_step,
    read_checkpoint_log_entries,
    read_finite_number,
    read_trainer_end_log_entries,
)

FINAL_STEP = 3


def build_log_entry(step: int) -> dict[str, float]:
    return {
        "step": step,
        "epoch": step / FINAL_STEP,
        "loss": 1.0 / step,
        "grad_norm": 0.25,
        "learning_rate": 2e-4,
    }


def build_expected_entry(step: int) -> TrainingLogEntry:
    return TrainingLogEntry(
        step=step,
        epoch=step / FINAL_STEP,
        loss=1.0 / step,
        grad_norm=0.25,
        learning_rate=2e-4,
    )


def write_trainer_state(checkpoint_dir: Path, step: int, last_logged_step: int) -> None:
    trainer_state_path = checkpoint_dir / f"checkpoint-{step}" / "trainer_state.json"
    trainer_state_path.parent.mkdir(parents=True)
    log_history = [build_log_entry(logged) for logged in range(1, last_logged_step + 1)]
    trainer_state_path.write_text(
        json.dumps({"global_step": step, "log_history": log_history}), encoding="utf-8"
    )


def write_trainer_end_log(log_path: Path, last_logged_step: int) -> None:
    log_path.write_text(
        json.dumps(
            [build_log_entry(logged) for logged in range(1, last_logged_step + 1)]
        ),
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [(1, 1.0), (0.5, 0.5), (True, None), ("0.5", None), (float("nan"), None)],
)
def test_read_finite_number_keeps_only_finite_numbers(
    value: object, expected: float | None
) -> None:
    assert read_finite_number(value) == expected


def test_extract_training_log_entries_keeps_logged_steps_with_metrics() -> None:
    log_history: list[Mapping[str, object]] = [
        build_log_entry(1),
        {"step": 2, "loss": 0.5},
        {"step": 3, "train_runtime": 12.0, "train_loss": 0.7},
        {"step": True, "loss": 0.1},
        {"loss": 0.1},
    ]

    assert extract_training_log_entries(log_history) == [
        build_expected_entry(1),
        TrainingLogEntry(
            step=2, epoch=None, loss=0.5, grad_norm=None, learning_rate=None
        ),
    ]


def test_trainer_end_log_callback_writes_log_history_at_train_end(
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "trainer_end_log_history.json"
    state = TrainerState(
        global_step=FINAL_STEP,
        log_history=[build_log_entry(step) for step in range(1, FINAL_STEP + 1)],
    )

    TrainerEndLogCallback(log_path).on_train_end(
        TrainingArguments(output_dir=str(tmp_path)), state, TrainerControl()
    )

    assert read_trainer_end_log_entries(log_path) == [
        build_expected_entry(step) for step in range(1, FINAL_STEP + 1)
    ]


def test_read_log_entries_return_empty_list_for_missing_or_broken_files(
    tmp_path: Path,
) -> None:
    broken_state_path = tmp_path / "trainer_state.json"
    broken_state_path.write_text(json.dumps(["not", "state"]), encoding="utf-8")

    assert read_checkpoint_log_entries(tmp_path / "missing.json") == []
    assert read_checkpoint_log_entries(broken_state_path) == []
    assert read_trainer_end_log_entries(tmp_path / "missing.json") == []


def test_reaches_final_step_checks_last_logged_step() -> None:
    entries = [build_expected_entry(1), build_expected_entry(2)]

    assert reaches_final_step(entries, 2) is True
    assert reaches_final_step(entries, FINAL_STEP) is False
    assert reaches_final_step([], 1) is False


def test_build_training_log_prefers_final_checkpoint_trainer_state(
    tmp_path: Path,
) -> None:
    checkpoint_dir = tmp_path / "checkpoints"
    write_trainer_state(checkpoint_dir, FINAL_STEP, FINAL_STEP)
    end_log_path = tmp_path / "trainer_end_log_history.json"
    write_trainer_end_log(end_log_path, FINAL_STEP)

    training_log = build_training_log(checkpoint_dir, FINAL_STEP, end_log_path)

    assert training_log == {
        "source": "checkpoints/checkpoint-3/trainer_state.json",
        "final_step": FINAL_STEP,
        "entries": [build_expected_entry(step) for step in range(1, FINAL_STEP + 1)],
    }


@pytest.mark.parametrize("checkpoint_last_step", [None, 2])
def test_build_training_log_falls_back_to_trainer_end_log(
    tmp_path: Path, checkpoint_last_step: int | None
) -> None:
    checkpoint_dir = tmp_path / "checkpoints"
    if checkpoint_last_step is not None:
        write_trainer_state(checkpoint_dir, FINAL_STEP, checkpoint_last_step)
    end_log_path = tmp_path / "trainer_end_log_history.json"
    write_trainer_end_log(end_log_path, FINAL_STEP)

    training_log = build_training_log(checkpoint_dir, FINAL_STEP, end_log_path)

    assert training_log["source"] == TRAINER_END_LOG_SOURCE
    assert [entry["step"] for entry in training_log["entries"]] == [1, 2, 3]


def test_build_training_log_refuses_logs_that_stop_before_final_step(
    tmp_path: Path,
) -> None:
    checkpoint_dir = tmp_path / "checkpoints"
    write_trainer_state(checkpoint_dir, FINAL_STEP, 2)
    end_log_path = tmp_path / "trainer_end_log_history.json"
    write_trainer_end_log(end_log_path, 2)

    with pytest.raises(ValueError, match="step 3 까지의 로그가 없다"):
        build_training_log(checkpoint_dir, FINAL_STEP, end_log_path)
