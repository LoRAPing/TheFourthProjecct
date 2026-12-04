import json
from pathlib import Path

import pytest

from kant4.finetune.train.hub_staging import (
    HUB_UPLOAD_PATTERNS,
    PUBLISHED_RECORD_FILENAMES,
    copy_final_model_files,
    read_completed_step,
    stage_hub_folder,
)
from kant4.finetune.train.manifests import update_run_manifest
from kant4.finetune.train.session_check import SessionReport
from kant4.finetune.train.settings import SftRunSettings, build_train_profile
from kant4.finetune.train.smoke_pipeline import (
    RunPaths,
    prepare_training_data,
    start_run,
)
from tests.finetune.train.fakes import FakeQwenTokenizer

FINAL_STEP = 3
MODEL_FILE_NAMES = [
    "adapter_model.safetensors",
    "adapter_config.json",
    "tokenizer_config.json",
    "chat_template.jinja",
]


def write_final_model_files(final_adapter_dir: Path, file_names: list[str]) -> None:
    final_adapter_dir.mkdir(parents=True)
    for file_name in file_names:
        (final_adapter_dir / file_name).write_text(file_name, encoding="utf-8")


@pytest.fixture
def completed_run_paths(
    smoke_settings: SftRunSettings,
    fake_tokenizer: FakeQwenTokenizer,
    session_report_stub: SessionReport,
) -> RunPaths:
    prepared = prepare_training_data(smoke_settings, fake_tokenizer)
    run_paths = start_run(
        smoke_settings,
        prepared,
        build_train_profile(smoke_settings),
        session_report_stub,
    )
    update_run_manifest(
        run_paths.run_manifest_path,
        {"status": "completed", "training_steps": FINAL_STEP},
    )
    write_final_model_files(
        run_paths.final_adapter_dir, [*MODEL_FILE_NAMES, "optimizer.pt"]
    )
    trainer_state_path = (
        run_paths.checkpoint_dir / f"checkpoint-{FINAL_STEP}" / "trainer_state.json"
    )
    trainer_state_path.parent.mkdir(parents=True)
    trainer_state_path.write_text(
        json.dumps({"log_history": [{"step": FINAL_STEP, "loss": 0.5}]}),
        encoding="utf-8",
    )
    return run_paths


def test_hub_upload_patterns_add_published_records_to_model_files() -> None:
    assert HUB_UPLOAD_PATTERNS[-3:] == PUBLISHED_RECORD_FILENAMES
    assert PUBLISHED_RECORD_FILENAMES == (
        "run_manifest.json",
        "dataset_manifest.json",
        "training_log.json",
    )


def test_copy_final_model_files_copies_only_upload_files(tmp_path: Path) -> None:
    final_adapter_dir = tmp_path / "final_adapter"
    staging_dir = tmp_path / "staging"
    staging_dir.mkdir()
    write_final_model_files(final_adapter_dir, [*MODEL_FILE_NAMES, "optimizer.pt"])

    copied_names = copy_final_model_files(final_adapter_dir, staging_dir)

    assert copied_names == [
        "adapter_model.safetensors",
        "adapter_config.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    ]
    assert sorted(path.name for path in staging_dir.iterdir()) == sorted(copied_names)


def test_copy_final_model_files_refuses_missing_required_file(tmp_path: Path) -> None:
    final_adapter_dir = tmp_path / "final_adapter"
    write_final_model_files(final_adapter_dir, ["adapter_config.json"])

    with pytest.raises(FileNotFoundError, match=r"adapter_model\.safetensors"):
        copy_final_model_files(final_adapter_dir, tmp_path)


def test_read_completed_step_requires_recorded_training_steps(
    completed_run_paths: RunPaths,
) -> None:
    assert read_completed_step(completed_run_paths) == FINAL_STEP
    update_run_manifest(completed_run_paths.run_manifest_path, {"training_steps": None})

    with pytest.raises(ValueError, match="training_steps 가 없다"):
        read_completed_step(completed_run_paths)


def test_stage_hub_folder_writes_model_files_published_records_and_log(
    completed_run_paths: RunPaths, tmp_path: Path
) -> None:
    staging_dir = tmp_path / "staging"
    staging_dir.mkdir()

    staged_folder = stage_hub_folder(completed_run_paths, staging_dir)

    published_run_manifest = json.loads(
        (staging_dir / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert staged_folder.folder_path == staging_dir
    assert staged_folder.file_names == [*MODEL_FILE_NAMES, *PUBLISHED_RECORD_FILENAMES]
    assert sorted(path.name for path in staging_dir.iterdir()) == sorted(
        staged_folder.file_names
    )
    assert staged_folder.training_log_source == (
        "checkpoints/checkpoint-3/trainer_state.json"
    )
    assert published_run_manifest["huggingface_commit_sha"] is None
    assert published_run_manifest["dataset_manifest"] == "dataset_manifest.json"


def test_stage_hub_folder_uses_completed_step_from_run_manifest(
    completed_run_paths: RunPaths, tmp_path: Path
) -> None:
    update_run_manifest(completed_run_paths.run_manifest_path, {"training_steps": 4})

    with pytest.raises(ValueError, match="step 4 까지의 로그가 없다"):
        stage_hub_folder(completed_run_paths, tmp_path)
