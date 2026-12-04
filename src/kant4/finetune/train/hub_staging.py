import shutil
from dataclasses import dataclass
from pathlib import Path

from .hub_publishing import (
    FINAL_MODEL_UPLOAD_PATTERNS,
    find_missing_final_model_files,
)
from .manifests import (
    DATASET_MANIFEST_FILENAME,
    RUN_MANIFEST_FILENAME,
    read_dataset_manifest,
    read_run_manifest,
    write_json_atomically,
)
from .published_manifests import (
    build_published_dataset_manifest,
    build_published_run_manifest,
)
from .smoke_pipeline import RunPaths
from .training_log import TRAINING_LOG_FILENAME, build_training_log

PUBLISHED_RECORD_FILENAMES = (
    RUN_MANIFEST_FILENAME,
    DATASET_MANIFEST_FILENAME,
    TRAINING_LOG_FILENAME,
)
HUB_UPLOAD_PATTERNS = (*FINAL_MODEL_UPLOAD_PATTERNS, *PUBLISHED_RECORD_FILENAMES)


@dataclass(frozen=True)
class StagedHubFolder:
    folder_path: Path
    file_names: list[str]
    training_log_source: str


def copy_final_model_files(final_adapter_dir: Path, staging_dir: Path) -> list[str]:
    missing_files = find_missing_final_model_files(final_adapter_dir)
    if missing_files:
        raise FileNotFoundError(
            f"{final_adapter_dir} 에 업로드할 파일이 없다: {missing_files}"
        )
    copied_names = [
        file_name
        for file_name in FINAL_MODEL_UPLOAD_PATTERNS
        if (final_adapter_dir / file_name).is_file()
    ]
    for file_name in copied_names:
        shutil.copy2(final_adapter_dir / file_name, staging_dir / file_name)
    return copied_names


def read_completed_step(run_paths: RunPaths) -> int:
    training_steps = read_run_manifest(run_paths.run_manifest_path)["training_steps"]
    if training_steps is None:
        raise ValueError(
            f"{run_paths.run_manifest_path} 에 training_steps 가 없다. "
            "학습·재개가 끝났는지 확인한다."
        )
    return training_steps


def stage_hub_folder(run_paths: RunPaths, staging_dir: Path) -> StagedHubFolder:
    model_file_names = copy_final_model_files(run_paths.final_adapter_dir, staging_dir)
    training_log = build_training_log(
        run_paths.checkpoint_dir,
        read_completed_step(run_paths),
        run_paths.trainer_end_log_path,
    )
    write_json_atomically(
        staging_dir / RUN_MANIFEST_FILENAME,
        build_published_run_manifest(read_run_manifest(run_paths.run_manifest_path)),
    )
    write_json_atomically(
        staging_dir / DATASET_MANIFEST_FILENAME,
        build_published_dataset_manifest(
            read_dataset_manifest(run_paths.dataset_manifest_path)
        ),
    )
    write_json_atomically(staging_dir / TRAINING_LOG_FILENAME, training_log)
    return StagedHubFolder(
        folder_path=staging_dir,
        file_names=[*model_file_names, *PUBLISHED_RECORD_FILENAMES],
        training_log_source=training_log["source"],
    )
