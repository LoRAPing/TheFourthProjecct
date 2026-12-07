import json
from pathlib import Path

import pytest

from kant4.finetune.evaluate.experiment_loader import (
    DEFAULTED_GENERATION_KEYS,
    RunDirNotEvaluableError,
    load_eval_target,
    select_eval_targets,
)
from kant4.finetune.train.manifests import RunStatus
from tests.finetune.evaluate.run_dir_builders import (
    SAMPLE_EVAL_DIRNAME,
    SAMPLE_EXPERIMENT_ID,
    SAMPLE_MODEL_ID,
    create_run_dir,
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
