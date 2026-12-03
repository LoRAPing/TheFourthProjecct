from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from kant4.finetune.train.manifests import (
    DATASET_MANIFEST_FILENAME,
    RUN_MANIFEST_FILENAME,
)
from kant4.finetune.train.oom_search import build_run_dir
from kant4.finetune.train.settings import SftRunSettings
from tests.finetune.train.fakes import FakeQwenTokenizer

if TYPE_CHECKING:
    from peft import PeftModel
    from transformers import PreTrainedTokenizerFast, Qwen3ForCausalLM

    from kant4.finetune.train.session_check import SessionReport

TRAINING_STACK_MODULES = (
    "torch",
    "transformers",
    "trl",
    "peft",
    "datasets",
    "tokenizers",
    "huggingface_hub",
)
TRAINING_STACK_TEST_FILES = [
    "test_answer_generation.py",
    "test_experiment_tracking.py",
    "test_hub_publishing.py",
    "test_model_setup.py",
    "test_optimizer_comparison.py",
    "test_session_check.py",
    "test_sft_training.py",
    "test_smoke_pipeline.py",
    "test_smoke_publishing.py",
    "test_training_metrics.py",
]


def is_training_stack_installed() -> bool:
    return all(
        importlib.util.find_spec(module_name) is not None
        for module_name in TRAINING_STACK_MODULES
    )


collect_ignore: list[str] = (
    [] if is_training_stack_installed() else TRAINING_STACK_TEST_FILES
)

SMOKE_SENTENCE = "당기 매출액은 전기 대비 12.5% 증가했다. "
SMOKE_CONTEXT_REPEATS = (2, 3, 25, 4, 5, 6, 7, 8, 3)
SMOKE_TOO_LONG_REPEATS = 60


def build_smoke_record(record_id: str, repeat: int) -> dict[str, str]:
    return {
        "id": record_id,
        "context": SMOKE_SENTENCE * repeat,
        "question": "당기 매출액 증가율은?",
        "reference_answer": "전기 대비 12.5% 증가했다.",
    }


@dataclass(frozen=True)
class SoftBlockManifestValues:
    over_limit_rows: list[dict[str, int | str | None]]
    over_limit_included: bool
    max_total_tokens: int
    training_max_length: int


def rewrite_as_soft_block_manifests(
    run_dir: Path, soft_block_values: SoftBlockManifestValues
) -> None:
    dataset_manifest_path = run_dir / DATASET_MANIFEST_FILENAME
    run_manifest_path = run_dir / RUN_MANIFEST_FILENAME
    dataset_values = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    run_values = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    dataset_values["max_total_tokens"] = soft_block_values.max_total_tokens
    dataset_values["over_limit_rows"] = soft_block_values.over_limit_rows
    dataset_values["over_limit_included"] = soft_block_values.over_limit_included
    for config_name in ("requested_config", "actual_config"):
        run_values[config_name]["max_total_tokens"] = soft_block_values.max_total_tokens
        run_values[config_name]["training_max_length"] = (
            soft_block_values.training_max_length
        )
    dataset_manifest_path.write_text(json.dumps(dataset_values), encoding="utf-8")
    run_manifest_path.write_text(json.dumps(run_values), encoding="utf-8")


def build_run_dir_at_fixed_time(
    output_root: str | Path, prefix: str, dataset_type: str, label: str, now: datetime
) -> Path:
    return build_run_dir(
        output_root,
        prefix,
        dataset_type,
        label,
        datetime(2026, 12, 3, 6, 15, tzinfo=UTC),
    )


def add_legacy_profile_keys(run_dir: Path) -> None:
    run_manifest_path = run_dir / RUN_MANIFEST_FILENAME
    run_values = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    for config_name in ("requested_config", "actual_config"):
        run_values[config_name]["profile_index"] = 0
        run_values[config_name]["profile_label"] = "initial"
        run_values[config_name]["profile_choice_reason"] = None
    run_manifest_path.write_text(json.dumps(run_values), encoding="utf-8")


@pytest.fixture
def fake_tokenizer() -> FakeQwenTokenizer:
    return FakeQwenTokenizer()


@pytest.fixture
def fake_colab_secrets(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    secrets: dict[str, str] = {}
    google_module = ModuleType("google")
    colab_module = ModuleType("google.colab")
    monkeypatch.setattr(
        colab_module, "userdata", SimpleNamespace(get=secrets.get), raising=False
    )
    monkeypatch.setattr(google_module, "colab", colab_module, raising=False)
    monkeypatch.setitem(sys.modules, "google", google_module)
    monkeypatch.setitem(sys.modules, "google.colab", colab_module)
    return secrets


@pytest.fixture
def sft_settings() -> SftRunSettings:
    return SftRunSettings(
        dataset_path="data/finetune/raw_test.jsonl", dataset_type="raw_test"
    )


@pytest.fixture
def smoke_dataset_path(tmp_path: Path) -> Path:
    dataset_lines = [
        json.dumps(build_smoke_record(f"q{index}", repeat), ensure_ascii=False)
        for index, repeat in enumerate(SMOKE_CONTEXT_REPEATS, start=1)
    ]
    dataset_lines[3:3] = [
        "",
        "{oops",
        json.dumps(
            {"id": "missing", "context": "지문", "question": "질문"}, ensure_ascii=False
        ),
        json.dumps(
            build_smoke_record("too-long", SMOKE_TOO_LONG_REPEATS), ensure_ascii=False
        ),
    ]
    dataset_path = tmp_path / "raw_test.jsonl"
    dataset_path.write_text("\n".join(dataset_lines) + "\n", encoding="utf-8")
    return dataset_path


@pytest.fixture
def smoke_settings(tmp_path: Path, smoke_dataset_path: Path) -> SftRunSettings:
    return SftRunSettings(
        dataset_path=str(smoke_dataset_path),
        dataset_type="raw_test",
        output_root=str(tmp_path / "runs"),
        max_total_tokens=1024,
        long_sample_min_tokens=500,
        optimizer="adamw_torch",
        bf16=False,
        max_new_tokens=16,
        min_new_tokens=4,
    )


@pytest.fixture
def session_report_stub() -> SessionReport:
    from tests.finetune.train.stack_builders import build_session_report_stub

    return build_session_report_stub()


@pytest.fixture
def tiny_chat_tokenizer() -> PreTrainedTokenizerFast:
    from tests.finetune.train.stack_builders import build_tiny_chat_tokenizer

    return build_tiny_chat_tokenizer()


@pytest.fixture
def tiny_base_model_factory(
    tiny_chat_tokenizer: PreTrainedTokenizerFast,
) -> Callable[[], Qwen3ForCausalLM]:
    from tests.finetune.train.stack_builders import build_tiny_base_model

    return partial(build_tiny_base_model, tiny_chat_tokenizer)


@pytest.fixture
def tiny_lora_model_factory(
    tiny_chat_tokenizer: PreTrainedTokenizerFast,
) -> Callable[[], PeftModel]:
    from tests.finetune.train.stack_builders import build_tiny_lora_model

    return partial(build_tiny_lora_model, tiny_chat_tokenizer)
