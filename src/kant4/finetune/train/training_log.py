import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypedDict

from transformers import (
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

from .jsonl_source import JsonValue
from .manifests import write_json_atomically

TRAINING_LOG_FILENAME = "training_log.json"
TRAINER_END_LOG_FILENAME = "trainer_end_log_history.json"
TRAINER_STATE_FILENAME = "trainer_state.json"
TRAINER_END_LOG_SOURCE = "trainer.state.log_history (학습 끝)"
LOGGED_METRIC_NAMES = ("loss", "grad_norm", "learning_rate")


class TrainingLogEntry(TypedDict):
    step: int
    epoch: float | None
    loss: float | None
    grad_norm: float | None
    learning_rate: float | None


class TrainingLog(TypedDict):
    source: str
    final_step: int
    entries: list[TrainingLogEntry]


def read_finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


def extract_training_log_entries(
    log_history: Sequence[Mapping[str, object]],
) -> list[TrainingLogEntry]:
    return [
        TrainingLogEntry(
            step=logged_step,
            epoch=read_finite_number(log_entry.get("epoch")),
            loss=read_finite_number(log_entry.get("loss")),
            grad_norm=read_finite_number(log_entry.get("grad_norm")),
            learning_rate=read_finite_number(log_entry.get("learning_rate")),
        )
        for log_entry in log_history
        if isinstance(logged_step := log_entry.get("step"), int)
        and not isinstance(logged_step, bool)
        and any(metric_name in log_entry for metric_name in LOGGED_METRIC_NAMES)
    ]


class TrainerEndLogCallback(TrainerCallback):
    def __init__(self, log_path: str | Path) -> None:
        self.log_path = Path(log_path)

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: object,
    ) -> None:
        write_json_atomically(
            self.log_path, extract_training_log_entries(state.log_history)
        )


def _read_json_value(path: Path) -> JsonValue:
    if not path.is_file():
        return None
    loaded_value: JsonValue = json.loads(path.read_text(encoding="utf-8"))
    return loaded_value


def _keep_object_entries(entries: JsonValue) -> list[dict[str, JsonValue]]:
    if not isinstance(entries, list):
        return []
    return [entry for entry in entries if isinstance(entry, dict)]


def read_checkpoint_log_entries(trainer_state_path: Path) -> list[TrainingLogEntry]:
    trainer_state = _read_json_value(trainer_state_path)
    if not isinstance(trainer_state, dict):
        return []
    return extract_training_log_entries(
        _keep_object_entries(trainer_state.get("log_history"))
    )


def read_trainer_end_log_entries(log_path: Path) -> list[TrainingLogEntry]:
    return extract_training_log_entries(
        _keep_object_entries(_read_json_value(log_path))
    )


def reaches_final_step(entries: Sequence[TrainingLogEntry], final_step: int) -> bool:
    return any(entry["step"] >= final_step for entry in entries)


def build_training_log(
    checkpoint_dir: str | Path, final_step: int, trainer_end_log_path: str | Path
) -> TrainingLog:
    checkpoint_name = f"{PREFIX_CHECKPOINT_DIR}-{final_step}"
    trainer_state_path = Path(checkpoint_dir) / checkpoint_name / TRAINER_STATE_FILENAME
    checkpoint_entries = read_checkpoint_log_entries(trainer_state_path)
    if reaches_final_step(checkpoint_entries, final_step):
        return TrainingLog(
            source=(
                f"{Path(checkpoint_dir).name}/{checkpoint_name}/{TRAINER_STATE_FILENAME}"
            ),
            final_step=final_step,
            entries=checkpoint_entries,
        )
    trainer_end_entries = read_trainer_end_log_entries(Path(trainer_end_log_path))
    if not reaches_final_step(trainer_end_entries, final_step):
        raise ValueError(
            f"{checkpoint_name}/{TRAINER_STATE_FILENAME} 와 학습 끝 기록 "
            f"{TRAINER_END_LOG_FILENAME} 모두 step {final_step} 까지의 로그가 없다. "
            "재개(9번 셀)가 끝까지 돌았는지 확인한다."
        )
    return TrainingLog(
        source=TRAINER_END_LOG_SOURCE,
        final_step=final_step,
        entries=trainer_end_entries,
    )
