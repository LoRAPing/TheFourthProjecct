from pathlib import Path

import pytest
from pydantic import SecretStr

from kant4.finetune.evaluate.base_target import (
    DEFAULT_BASE_OUTPUT_DIR,
    BaseModelEvalSettings,
    build_base_eval_target,
    expand_base_quantizations,
    prepare_base_eval_inputs,
)
from kant4.finetune.evaluate.dev_input import DevDataset
from kant4.finetune.evaluate.eval_conditions import (
    build_generation_conditions,
    confirm_generation_conditions,
)
from kant4.finetune.evaluate.eval_preparation import describe_eval_inputs
from kant4.finetune.evaluate.eval_settings import build_judge_run_settings
from kant4.finetune.evaluate.experiment_loader import (
    build_current_training_prompt_record,
)
from tests.finetune.evaluate.run_dir_builders import (
    SAMPLE_DEV_FILE_SHA256,
    SAMPLE_EVAL_DIRNAME,
    SAMPLE_JUDGE_MODEL_NAME,
    build_dev_row,
    build_eval_target,
    write_jsonl,
)

ADAPTER_GENERATION_CONFIG_KEYS = {
    "model_id",
    "model_revision",
    "tokenizer_id",
    "tokenizer_revision",
    "use_exact_model_name",
    "training_max_total_tokens",
    "include_over_limit_samples",
    "eval_length",
    "bf16",
    "end_of_turn_token",
    "enable_thinking",
    "max_new_tokens",
    "min_new_tokens",
    "do_sample",
    "quantization",
    "defaulted_keys",
    "training_prompt",
}


def build_base_settings(
    base_output_dir: Path,
    base_quantization: str = "both",
    dev_path: str = "dev.jsonl",
    max_eval_rows: int | None = None,
) -> BaseModelEvalSettings:
    return BaseModelEvalSettings(
        dev_path=dev_path,
        base_quantization=base_quantization,
        base_output_dir=str(base_output_dir),
        judge_model_name=SAMPLE_JUDGE_MODEL_NAME,
        max_eval_rows=max_eval_rows,
    )


def test_base_model_eval_settings_defaults_to_both_quantizations_on_drive() -> None:
    settings = BaseModelEvalSettings(dev_path="dev.jsonl")
    assert settings.base_quantization == "both"
    assert settings.base_output_dir == DEFAULT_BASE_OUTPUT_DIR
    assert settings.eval_dirname == "evaluation/dev"


@pytest.mark.parametrize("base_quantization", ["fp16", "NF4", "", "int4"])
def test_base_model_eval_settings_rejects_unknown_quantization(
    tmp_path: Path, base_quantization: str
) -> None:
    with pytest.raises(ValueError, match=r"\['both', 'nf4', 'int8'\]"):
        build_base_settings(tmp_path, base_quantization)


def test_base_model_eval_settings_rejects_empty_output_dir() -> None:
    with pytest.raises(ValueError, match="base_output_dir"):
        BaseModelEvalSettings(dev_path="dev.jsonl", base_output_dir=" ")


def test_base_model_eval_settings_keeps_common_checks(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_eval_rows"):
        build_base_settings(tmp_path, max_eval_rows=0)


@pytest.mark.parametrize(
    ("base_quantization", "expected_quantizations"),
    [("both", ("nf4", "int8")), ("nf4", ("nf4",)), ("int8", ("int8",))],
)
def test_expand_base_quantizations_returns_quantizations_in_order(
    base_quantization: str, expected_quantizations: tuple[str, ...]
) -> None:
    assert expand_base_quantizations(base_quantization) == expected_quantizations


def test_build_base_eval_target_needs_no_manifest_or_adapter(tmp_path: Path) -> None:
    base_output_dir = tmp_path / "base"
    target = build_base_eval_target(build_base_settings(base_output_dir), "nf4")
    assert target.run_dir == base_output_dir / "base-nf4"
    assert target.experiment_id == "base-Qwen3-14B-nf4"
    assert target.final_adapter_dir is None
    assert target.final_adapter_file_sha256 == {}
    assert target.eval_paths.eval_dir == base_output_dir / "base-nf4" / "evaluation/dev"
    assert target.generation_settings.dataset_path == "dev.jsonl"
    assert target.generation_settings.include_over_limit_samples is True
    assert not base_output_dir.exists()


def test_build_base_eval_target_marks_generation_config_as_base(
    tmp_path: Path,
) -> None:
    generation_config = build_base_eval_target(
        build_base_settings(tmp_path), "int8"
    ).generation_config
    assert generation_config.get("evaluated_model") == "base"
    assert set(generation_config) == ADAPTER_GENERATION_CONFIG_KEYS | {
        "evaluated_model"
    }
    assert generation_config["quantization"] == "int8"
    assert generation_config["model_id"] == "unsloth/Qwen3-14B"
    assert generation_config["training_max_total_tokens"] == 4096
    assert generation_config["include_over_limit_samples"] is True
    assert generation_config["eval_length"] is None
    assert generation_config["defaulted_keys"] == []
    assert generation_config["training_prompt"] == (
        build_current_training_prompt_record()
    )


def test_adapter_target_generation_config_has_no_evaluated_model(
    tmp_path: Path,
) -> None:
    adapter_target = build_eval_target(tmp_path / "run")
    assert set(adapter_target.generation_config) == ADAPTER_GENERATION_CONFIG_KEYS


def test_adapter_conditions_recorded_without_evaluated_model_still_match(
    tmp_path: Path,
) -> None:
    adapter_target = build_eval_target(tmp_path / "run")
    dev_dataset = DevDataset(
        path=Path("dev.jsonl"), file_sha256=SAMPLE_DEV_FILE_SHA256, records=[]
    )
    generation_conditions = build_generation_conditions(adapter_target, dev_dataset, {})
    confirm_generation_conditions(adapter_target.eval_paths, generation_conditions)
    adapter_target.eval_paths.generations_path.write_text(
        '{"record_id": "q1"}\n', encoding="utf-8"
    )
    confirm_generation_conditions(adapter_target.eval_paths, generation_conditions)
    recorded_text = adapter_target.eval_paths.eval_conditions_path.read_text("utf-8")
    assert "evaluated_model" not in recorded_text


def test_prepare_base_eval_inputs_builds_one_target_per_quantization(
    tmp_path: Path,
) -> None:
    dev_path = write_jsonl(
        tmp_path / "dev.jsonl", [build_dev_row(f"q{index}") for index in range(3)]
    )
    base_output_dir = tmp_path / "base"
    inputs = prepare_base_eval_inputs(
        build_base_settings(base_output_dir, dev_path=str(dev_path), max_eval_rows=2)
    )
    view = describe_eval_inputs(inputs)
    assert [target.run_dir for target in inputs.targets] == [
        base_output_dir / "base-nf4",
        base_output_dir / "base-int8",
    ]
    assert [target.generation_config["quantization"] for target in inputs.targets] == [
        "nf4",
        "int8",
    ]
    assert [record.record_id for record in inputs.records] == ["q0", "q1"]
    assert inputs.rejected_run_dirs == []
    assert view["dev_rows"] == 3
    assert view["rejected_run_dirs"] == []


def test_prepare_base_eval_inputs_builds_single_target_for_one_quantization(
    tmp_path: Path,
) -> None:
    dev_path = write_jsonl(tmp_path / "dev.jsonl", [build_dev_row("q0")])
    inputs = prepare_base_eval_inputs(
        build_base_settings(tmp_path / "base", "int8", dev_path=str(dev_path))
    )
    assert [target.experiment_id for target in inputs.targets] == [
        "base-Qwen3-14B-int8"
    ]
    assert inputs.targets[0].eval_paths.eval_dir == (
        tmp_path / "base" / "base-int8" / SAMPLE_EVAL_DIRNAME
    )


def test_build_judge_run_settings_accepts_base_model_eval_settings(
    tmp_path: Path,
) -> None:
    judge_settings = build_judge_run_settings(
        build_base_settings(tmp_path), SecretStr("sample-value")
    )
    assert judge_settings.endpoint.model_name == SAMPLE_JUDGE_MODEL_NAME
