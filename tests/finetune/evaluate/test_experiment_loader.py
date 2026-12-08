import hashlib
import json
from pathlib import Path

import pytest

from kant4.finetune.evaluate.experiment_loader import (
    DEFAULTED_GENERATION_KEYS,
    SUPPORTED_EVAL_QUANTIZATIONS,
    RunDirNotEvaluableError,
    build_current_training_prompt_record,
    load_eval_target,
    select_eval_targets,
)
from kant4.finetune.train.manifests import (
    DATASET_MANIFEST_FILENAME,
    QUANTIZATION_BIT_WIDTHS,
    RunStatus,
)
from kant4.finetune.train.settings import QUANTIZATION_TYPE, SftRunSettings
from kant4.rag.prompting import PROMPT_VERSION
from tests.finetune.evaluate.run_dir_builders import (
    FINAL_ADAPTER_FILES,
    SAMPLE_EVAL_DIRNAME,
    SAMPLE_EXPERIMENT_ID,
    SAMPLE_MODEL_ID,
    create_run_dir,
    rewrite_include_over_limit_samples,
)


def test_load_eval_target_builds_generation_settings_from_actual_config(
    tmp_path: Path,
) -> None:
    run_dir = create_run_dir(tmp_path / "run")
    target = load_eval_target(run_dir, "dev.jsonl", SAMPLE_EVAL_DIRNAME)
    assert target.experiment_id == SAMPLE_EXPERIMENT_ID
    assert target.final_adapter_dir == run_dir / "final_adapter"
    assert target.generation_settings.model_id == SAMPLE_MODEL_ID
    assert target.generation_settings.max_total_tokens == 4096
    assert target.generation_config["defaulted_keys"] == list(DEFAULTED_GENERATION_KEYS)
    assert target.generation_config["do_sample"] is False
    assert target.eval_paths.eval_dir == run_dir / SAMPLE_EVAL_DIRNAME
    assert target.generation_config["training_prompt"] == (
        build_current_training_prompt_record()
    )


def rewrite_actual_config(run_dir: Path, changed_values: dict[str, int]) -> None:
    manifest_path = run_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["actual_config"].update(changed_values)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def test_load_eval_target_records_training_limit_and_leaves_eval_length_unmeasured(
    tmp_path: Path,
) -> None:
    run_dir = create_run_dir(tmp_path / "run")
    rewrite_actual_config(run_dir, {"max_total_tokens": 3000})
    target = load_eval_target(run_dir, "dev.jsonl", SAMPLE_EVAL_DIRNAME)
    assert target.generation_config["training_max_total_tokens"] == 3000
    assert target.generation_settings.max_total_tokens == 3000
    assert target.generation_config["eval_length"] is None
    assert "max_total_tokens" not in target.generation_config


@pytest.mark.parametrize("include_over_limit_samples", [True, False])
def test_load_eval_target_reads_include_over_limit_samples_from_dataset_manifest(
    tmp_path: Path, include_over_limit_samples: bool
) -> None:
    run_dir = create_run_dir(tmp_path / "run")
    rewrite_include_over_limit_samples(run_dir, include_over_limit_samples)
    target = load_eval_target(run_dir, "dev.jsonl", SAMPLE_EVAL_DIRNAME)
    assert target.generation_config["include_over_limit_samples"] is (
        include_over_limit_samples
    )
    assert target.generation_settings.include_over_limit_samples is (
        include_over_limit_samples
    )
    assert target.generation_config["defaulted_keys"] == list(DEFAULTED_GENERATION_KEYS)


def test_load_eval_target_defaults_include_over_limit_samples_when_not_recorded(
    tmp_path: Path,
) -> None:
    run_dir = create_run_dir(tmp_path / "run")
    rewrite_include_over_limit_samples(run_dir, None)
    target = load_eval_target(run_dir, "dev.jsonl", SAMPLE_EVAL_DIRNAME)
    default_settings = SftRunSettings(dataset_path="x.jsonl", dataset_type="curated")
    assert target.generation_config["include_over_limit_samples"] is (
        default_settings.include_over_limit_samples
    )
    assert target.generation_config["include_over_limit_samples"] is True
    assert target.generation_config["defaulted_keys"] == [
        *DEFAULTED_GENERATION_KEYS,
        "include_over_limit_samples",
    ]


def test_load_eval_target_rejects_non_boolean_include_over_limit_samples(
    tmp_path: Path,
) -> None:
    run_dir = create_run_dir(tmp_path / "run")
    rewrite_dataset_manifest(run_dir, {"include_over_limit_samples": "yes"})
    with pytest.raises(RunDirNotEvaluableError, match="include_over_limit_samples"):
        load_eval_target(run_dir, "dev.jsonl", SAMPLE_EVAL_DIRNAME)


def test_load_eval_target_hashes_each_final_adapter_file(tmp_path: Path) -> None:
    run_dir = create_run_dir(tmp_path / "run")
    target = load_eval_target(run_dir, "dev.jsonl", SAMPLE_EVAL_DIRNAME)
    expected_sha256 = hashlib.sha256(b"{}").hexdigest()
    assert target.final_adapter_file_sha256 == {
        file_name: expected_sha256 for file_name in FINAL_ADAPTER_FILES
    }


def rewrite_dataset_manifest(
    run_dir: Path, changed_values: dict[str, str], removed_keys: tuple[str, ...] = ()
) -> None:
    manifest_path = run_dir / DATASET_MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(changed_values)
    for removed_key in removed_keys:
        del manifest[removed_key]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def test_select_eval_targets_rejects_run_trained_with_other_prompt_version(
    tmp_path: Path,
) -> None:
    good_run = create_run_dir(tmp_path / "good")
    old_prompt_run = create_run_dir(tmp_path / "old-prompt")
    rewrite_dataset_manifest(old_prompt_run, {"prompt_version": "v2"})
    selection = select_eval_targets(
        [str(good_run), str(old_prompt_run)], "dev.jsonl", SAMPLE_EVAL_DIRNAME
    )
    assert [target.run_dir for target in selection.targets] == [good_run]
    assert [item.run_dir for item in selection.rejected] == [str(old_prompt_run)]
    reason = selection.rejected[0].reason
    assert f"prompt_version: 학습 'v2' / 지금 코드 {PROMPT_VERSION!r}" in (reason)
    assert "system_instruction_sha256" not in reason


@pytest.mark.parametrize(
    "prompt_key", ["system_instruction_sha256", "clarification_message_sha256"]
)
def test_load_eval_target_rejects_changed_prompt_hash(
    tmp_path: Path, prompt_key: str
) -> None:
    run_dir = create_run_dir(tmp_path / "run")
    rewrite_dataset_manifest(run_dir, {prompt_key: "f" * 64})
    with pytest.raises(RunDirNotEvaluableError, match=f"{prompt_key}: 학습 'f+'"):
        load_eval_target(run_dir, "dev.jsonl", SAMPLE_EVAL_DIRNAME)


def test_load_eval_target_rejects_manifest_without_prompt_record(
    tmp_path: Path,
) -> None:
    run_dir = create_run_dir(tmp_path / "run")
    rewrite_dataset_manifest(
        run_dir,
        {},
        ("prompt_version", "system_instruction_sha256", "clarification_message_sha256"),
    )
    with pytest.raises(RunDirNotEvaluableError) as raised:
        load_eval_target(run_dir, "dev.jsonl", SAMPLE_EVAL_DIRNAME)
    reason = str(raised.value)
    assert "prompt_version: 학습 기록 없음" in reason
    assert "system_instruction_sha256: 학습 기록 없음" in reason
    assert "clarification_message_sha256: 학습 기록 없음" in reason


@pytest.mark.parametrize(
    ("status", "training_steps"), [("running", 2), ("completed", 2), ("failed", None)]
)
def test_load_eval_target_rejects_incomplete_training(
    tmp_path: Path, status: RunStatus, training_steps: int | None
) -> None:
    run_dir = create_run_dir(tmp_path / "run", status, training_steps)
    with pytest.raises(RunDirNotEvaluableError, match="학습이 완료되지 않았다"):
        load_eval_target(run_dir, "dev.jsonl", SAMPLE_EVAL_DIRNAME)


def test_load_eval_target_rejects_missing_final_adapter(tmp_path: Path) -> None:
    run_dir = create_run_dir(tmp_path / "run", with_adapter=False)
    with pytest.raises(RunDirNotEvaluableError, match="final_adapter/ 가 없다"):
        load_eval_target(run_dir, "dev.jsonl", SAMPLE_EVAL_DIRNAME)


def test_load_eval_target_rejects_adapter_without_weights(tmp_path: Path) -> None:
    run_dir = create_run_dir(tmp_path / "run")
    (run_dir / "final_adapter" / "adapter_model.safetensors").unlink()
    with pytest.raises(RunDirNotEvaluableError, match=r"adapter_model\.safetensors"):
        load_eval_target(run_dir, "dev.jsonl", SAMPLE_EVAL_DIRNAME)


def test_load_eval_target_rejects_missing_run_manifest(tmp_path: Path) -> None:
    with pytest.raises(RunDirNotEvaluableError, match="매니페스트를 읽지 못했다"):
        load_eval_target(tmp_path / "missing", "dev.jsonl", SAMPLE_EVAL_DIRNAME)


def test_load_eval_target_rejects_actual_config_without_model_id(
    tmp_path: Path,
) -> None:
    run_dir = create_run_dir(tmp_path / "run")
    manifest_path = run_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["actual_config"]["model_id"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RunDirNotEvaluableError, match="model_id"):
        load_eval_target(run_dir, "dev.jsonl", SAMPLE_EVAL_DIRNAME)


def test_select_eval_targets_keeps_rejected_reasons(tmp_path: Path) -> None:
    good_run = create_run_dir(tmp_path / "good")
    running_run = create_run_dir(tmp_path / "running", "running", 1)
    selection = select_eval_targets(
        [str(good_run), str(running_run)], "dev.jsonl", SAMPLE_EVAL_DIRNAME
    )
    assert [target.run_dir for target in selection.targets] == [good_run]
    assert [item.run_dir for item in selection.rejected] == [str(running_run)]
    assert "status=running" in selection.rejected[0].reason


def test_select_eval_targets_rejects_eval_dir_inside_final_adapter(
    tmp_path: Path,
) -> None:
    run_dir = create_run_dir(tmp_path / "run")
    with pytest.raises(RunDirNotEvaluableError, match="final_adapter"):
        select_eval_targets([str(run_dir)], "dev.jsonl", "final_adapter/eval")


def test_select_eval_targets_fails_when_no_target_is_left(tmp_path: Path) -> None:
    run_dir = create_run_dir(tmp_path / "run", with_adapter=False)
    with pytest.raises(
        RunDirNotEvaluableError, match="평가할 수 있는 실행 폴더가 없다"
    ):
        select_eval_targets([str(run_dir)], "dev.jsonl", SAMPLE_EVAL_DIRNAME)


@pytest.mark.parametrize("quantization", ["int8", "nf4"])
def test_load_eval_target_records_training_quantization(
    tmp_path: Path, quantization: str
) -> None:
    run_dir = create_run_dir(tmp_path / "run", quantization=quantization)
    target = load_eval_target(run_dir, "dev.jsonl", SAMPLE_EVAL_DIRNAME)
    assert target.generation_config["quantization"] == quantization


@pytest.mark.parametrize(
    ("quantization", "recorded_text"), [("fp16", "'fp16'"), (None, "기록 없음")]
)
def test_select_eval_targets_rejects_unsupported_quantization(
    tmp_path: Path, quantization: str | None, recorded_text: str
) -> None:
    good_run = create_run_dir(tmp_path / "good")
    unsupported_run = create_run_dir(
        tmp_path / "unsupported", quantization=quantization
    )
    selection = select_eval_targets(
        [str(good_run), str(unsupported_run)], "dev.jsonl", SAMPLE_EVAL_DIRNAME
    )
    assert [target.run_dir for target in selection.targets] == [good_run]
    assert [item.run_dir for item in selection.rejected] == [str(unsupported_run)]
    reason = selection.rejected[0].reason
    assert "actual_config.quantization" in reason
    assert f"기록 {recorded_text}" in reason
    assert "지원하는 값 ['int8', 'nf4']" in reason


def test_supported_eval_quantizations_match_training_labels() -> None:
    assert QUANTIZATION_TYPE in SUPPORTED_EVAL_QUANTIZATIONS
    assert set(SUPPORTED_EVAL_QUANTIZATIONS) == set(QUANTIZATION_BIT_WIDTHS)
