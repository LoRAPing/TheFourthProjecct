"""dataset_manifest.json과 run_manifest.json을 읽고 씀.
재개 시 파일·학습 예제 해시, 선택 행 순서, 설정이 기록과 같은지도 비교."""

import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, TypedDict, cast

from .jsonl_source import REQUIRED_FIELDS, JsonObject, JsonValue, compute_file_sha256
from .settings import ActualConfig, SftRunSettings

DATASET_MANIFEST_FILENAME = "dataset_manifest.json"
RUN_MANIFEST_FILENAME = "run_manifest.json"
DATASET_NAME = "FinDartBench"
DATASET_SOURCE = "davidkim205/FinDartBench"

CheckStatus = Literal["passed", "failed", "not_run", "unverified"]
RunStatus = Literal["pending", "running", "completed", "failed", "interrupted"]
RestoreStatus = Literal["passed", "unverified", "mismatch", "not_run"]
RESUME_DATASET_KEYS = (
    "file_sha256",
    "training_examples_sha256",
    "dataset_type",
    "dataset_version",
    "field_mapping",
)
REMOVED_ACTUAL_CONFIG_KEYS = frozenset(
    {"training_max_length", "profile_index", "profile_label", "profile_choice_reason"}
)
QUANTIZATION_BIT_WIDTHS = {"nf4": "4bit", "int8": "8bit"}
UNKNOWN_BIT_WIDTH = "비트 수 미상"


class ExcludedRow(TypedDict):
    row_number: int
    record_id: str | None
    reason: str
    token_count: int | None


class DatasetManifest(TypedDict):
    dataset_name: str
    dataset_source: str
    dataset_version: str | None
    dataset_type: str
    source_path: str
    file_sha256: str
    field_mapping: dict[str, str]
    training_examples_sha256: str
    total_samples: int
    valid_samples: int
    excluded_samples: int
    excluded_rows: list[ExcludedRow]
    required_fields: list[str]
    max_total_tokens: int
    created_at: str


class PipelineCheck(TypedDict):
    status: CheckStatus
    detail: JsonValue


class RunManifest(TypedDict):
    experiment_id: str
    dataset_manifest: str
    train_samples: int
    selected_row_numbers: list[int]
    model_id: str
    model_revision: str | None
    weight_repo_id: str | None
    weight_revision: str | None
    framework: str
    training_method: str
    quantization: JsonObject
    requested_config: ActualConfig
    actual_config: ActualConfig
    environment: JsonObject
    training_steps: int | None
    peak_vram_gib: float | None
    peak_vram_basis: str | None
    training_time_seconds: float | None
    final_loss: float | None
    checkpoint_path: str | None
    status: RunStatus
    failure_stage: str | None
    huggingface_repo_id: str | None
    huggingface_branch: str | None
    huggingface_commit_sha: str | None
    upload_status: CheckStatus
    hub_reload_status: CheckStatus
    base_weights_restore_status: RestoreStatus
    restored_weight_repo_id: str | None
    restored_weight_revision: str | None
    pipeline_checks: dict[str, PipelineCheck]
    updated_at: str


class ResumeRejectionCheck(TypedDict):
    passed: bool
    reordered_selection_blocked: bool
    reduced_selection_blocked: bool
    manifests_unchanged: bool


class ResumeMismatchError(Exception):
    pass


@dataclass(frozen=True)
class DatasetRowSummary:
    total_samples: int
    valid_samples: int
    excluded_rows: list[ExcludedRow]


def format_utc_timestamp(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat(timespec="seconds")


def write_json_atomically(
    path: str | Path, payload: Mapping[str, object] | Sequence[Mapping[str, object]]
) -> None:
    target_path = Path(path)
    serialized_text = (
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        dir=target_path.parent, prefix=f".{target_path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as temporary_file:
            temporary_file.write(serialized_text)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_name, target_path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def build_dataset_manifest(
    settings: SftRunSettings,
    file_sha256: str,
    row_summary: DatasetRowSummary,
    created_at: datetime,
    training_examples_sha256: str,
) -> DatasetManifest:
    total_samples = row_summary.total_samples
    valid_samples = row_summary.valid_samples
    excluded_rows = row_summary.excluded_rows
    if total_samples != valid_samples + len(excluded_rows):
        raise ValueError(
            f"전체 {total_samples} 건 != 유효 {valid_samples} 건 + "
            f"제외 {len(excluded_rows)} 건. 행 집계 단계를 확인한다."
        )
    return DatasetManifest(
        dataset_name=DATASET_NAME,
        dataset_source=DATASET_SOURCE,
        dataset_version=settings.dataset_version,
        dataset_type=settings.dataset_type,
        source_path=settings.dataset_path,
        file_sha256=file_sha256,
        field_mapping=dict(settings.field_mapping),
        training_examples_sha256=training_examples_sha256,
        total_samples=total_samples,
        valid_samples=valid_samples,
        excluded_samples=len(excluded_rows),
        excluded_rows=excluded_rows,
        required_fields=list(REQUIRED_FIELDS),
        max_total_tokens=settings.max_total_tokens,
        created_at=format_utc_timestamp(created_at),
    )


def _read_json_object(path: str | Path, required_keys: frozenset[str]) -> JsonObject:
    loaded_value: JsonValue = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(loaded_value, dict):
        raise TypeError(f"{path} 의 최상위 값이 JSON 객체가 아니다")
    missing_keys = sorted(required_keys - loaded_value.keys())
    if missing_keys:
        raise ValueError(f"{path} 에 필드가 없다: {missing_keys}")
    return loaded_value


def read_dataset_manifest(path: str | Path) -> DatasetManifest:
    return cast(
        DatasetManifest, _read_json_object(path, DatasetManifest.__required_keys__)
    )


def read_run_manifest(path: str | Path) -> RunManifest:
    return cast(RunManifest, _read_json_object(path, RunManifest.__required_keys__))


def update_run_manifest(
    path: str | Path, changes: Mapping[str, JsonValue]
) -> RunManifest:
    unknown_keys = sorted(changes.keys() - RunManifest.__required_keys__)
    if unknown_keys:
        raise KeyError(f"run manifest 에 없는 필드: {unknown_keys}")
    updated_manifest = cast(RunManifest, {**read_run_manifest(path), **changes})
    updated_manifest["updated_at"] = format_utc_timestamp(datetime.now(UTC))
    write_json_atomically(path, updated_manifest)
    return updated_manifest


def _describe_selection_difference(
    recorded: list[int], current: list[int]
) -> str | None:
    if recorded == current:
        return None
    first_difference = _find_first_difference_index(recorded, current)
    return (
        f"selected_row_numbers: 기록 {len(recorded)} 행 / 현재 {len(current)} 행, "
        f"{first_difference} 번째 위치부터 다르다"
    )


def _find_first_difference_index(recorded: list[int], current: list[int]) -> int:
    for position, (recorded_row, current_row) in enumerate(
        zip(recorded, current, strict=False)
    ):
        if recorded_row != current_row:
            return position
    return min(len(recorded), len(current))


def _describe_config_differences(
    recorded: Mapping[str, object], current: Mapping[str, object]
) -> list[str]:
    return [
        f"actual_config.{config_key}: 기록 {recorded.get(config_key)!r} / "
        f"현재 {current.get(config_key)!r}"
        for config_key in sorted(
            (recorded.keys() | current.keys()) - REMOVED_ACTUAL_CONFIG_KEYS
        )
        if recorded.get(config_key) != current.get(config_key)
    ]


def _describe_dataset_differences(
    recorded: Mapping[str, object], current: Mapping[str, object]
) -> list[str]:
    return [
        f"{dataset_key}: 기록 {recorded.get(dataset_key)!r} / "
        f"현재 {current.get(dataset_key)!r}"
        for dataset_key in RESUME_DATASET_KEYS
        if recorded.get(dataset_key) != current.get(dataset_key)
    ]


def _describe_included_over_limit_rows(
    recorded_dataset_manifest: Mapping[str, object],
) -> str | None:
    over_limit_rows = recorded_dataset_manifest.get("over_limit_rows")
    if recorded_dataset_manifest.get("over_limit_included") is not True:
        return None
    if not isinstance(over_limit_rows, list) or not over_limit_rows:
        return None
    over_limit_row_numbers = [
        over_limit_row.get("row_number")
        for over_limit_row in cast(list[Mapping[str, object]], over_limit_rows)
    ]
    return (
        f"저장 당시 상한 {recorded_dataset_manifest.get('max_total_tokens')} 토큰을 "
        f"넘는 {len(over_limit_row_numbers)}행(행 번호 {over_limit_row_numbers})이 "
        "학습에 포함됐으나 현재 전처리는 상한 초과 행을 제외한다"
    )


def _reject_changed_quantization(
    run_dir: str | Path,
    recorded_config: Mapping[str, object],
    current_config: ActualConfig,
) -> None:
    recorded_quantization = recorded_config.get("quantization")
    current_quantization = current_config["quantization"]
    if recorded_quantization == current_quantization:
        return
    recorded_bits = QUANTIZATION_BIT_WIDTHS.get(
        str(recorded_quantization), UNKNOWN_BIT_WIDTH
    )
    current_bits = QUANTIZATION_BIT_WIDTHS.get(current_quantization, UNKNOWN_BIT_WIDTH)
    raise ResumeMismatchError(
        f"재개를 중단한다. {run_dir} 는 기반 모델을 {recorded_quantization!r}"
        f"({recorded_bits})로 불러 학습한 실행이고, 현재 설정은 "
        f"{current_quantization!r}({current_bits})라 양자화 방식이 달라 이어 학습할 수 "
        "없다. 기존 실행 폴더와 기록은 그대로 두고, 1번 설정 셀의 resume_run_dir 를 "
        f"None 으로 바꿔 8번부터 새 {current_bits} 실행을 시작한다."
    )


def validate_resume_inputs(
    run_dir: str | Path,
    current_dataset_manifest: DatasetManifest,
    selected_row_numbers: Sequence[int],
    actual_config: ActualConfig,
) -> None:
    recorded_dataset_manifest = read_dataset_manifest(
        Path(run_dir) / DATASET_MANIFEST_FILENAME
    )
    run_manifest = read_run_manifest(Path(run_dir) / RUN_MANIFEST_FILENAME)
    _reject_changed_quantization(run_dir, run_manifest["actual_config"], actual_config)
    differences = _describe_dataset_differences(
        recorded_dataset_manifest, current_dataset_manifest
    )
    selection_difference = _describe_selection_difference(
        run_manifest["selected_row_numbers"], list(selected_row_numbers)
    )
    if selection_difference is not None:
        differences.append(selection_difference)
    differences.extend(
        _describe_config_differences(run_manifest["actual_config"], actual_config)
    )
    over_limit_note = _describe_included_over_limit_rows(recorded_dataset_manifest)
    if differences and over_limit_note is not None:
        differences.append(over_limit_note)
    if differences:
        raise ResumeMismatchError(
            f"재개를 중단한다. {run_dir} 의 기록과 현재 입력이 다르다: "
            + "; ".join(differences)
        )


def _is_resume_blocked(
    run_dir: str | Path,
    current_dataset_manifest: DatasetManifest,
    selected_row_numbers: Sequence[int],
    actual_config: ActualConfig,
) -> bool:
    try:
        validate_resume_inputs(
            run_dir, current_dataset_manifest, selected_row_numbers, actual_config
        )
    except ResumeMismatchError:
        return True
    return False


def _hash_manifest_files(run_dir: str | Path) -> list[str]:
    return [
        compute_file_sha256(Path(run_dir) / manifest_filename)
        for manifest_filename in (DATASET_MANIFEST_FILENAME, RUN_MANIFEST_FILENAME)
    ]


def check_resume_rejects_changed_selection(
    run_dir: str | Path,
    current_dataset_manifest: DatasetManifest,
    selected_row_numbers: Sequence[int],
    actual_config: ActualConfig,
) -> ResumeRejectionCheck:
    hashes_before = _hash_manifest_files(run_dir)
    reordered_blocked = _is_resume_blocked(
        run_dir,
        current_dataset_manifest,
        list(reversed(selected_row_numbers)),
        actual_config,
    )
    reduced_blocked = _is_resume_blocked(
        run_dir,
        current_dataset_manifest,
        list(selected_row_numbers)[:-1],
        actual_config,
    )
    manifests_unchanged = hashes_before == _hash_manifest_files(run_dir)
    return ResumeRejectionCheck(
        passed=reordered_blocked and reduced_blocked and manifests_unchanged,
        reordered_selection_blocked=reordered_blocked,
        reduced_selection_blocked=reduced_blocked,
        manifests_unchanged=manifests_unchanged,
    )
