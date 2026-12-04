import dataclasses
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TypedDict

import pytest

from kant4.finetune.train.chat_tokenization import compute_system_instruction_sha256
from kant4.finetune.train.manifests import (
    DATASET_MANIFEST_FILENAME,
    RUN_MANIFEST_FILENAME,
    DatasetManifest,
    DatasetRowSummary,
    ExcludedRow,
    OverLimitRow,
    ResumeMismatchError,
    RunManifest,
    build_dataset_manifest,
    check_resume_rejects_changed_selection,
    format_utc_timestamp,
    read_dataset_manifest,
    read_run_manifest,
    update_run_manifest,
    validate_resume_inputs,
    write_json_atomically,
)
from kant4.finetune.train.settings import (
    ActualConfig,
    SftRunSettings,
    build_actual_config,
    build_train_profile,
)
from kant4.rag.prompting import PROMPT_VERSION
from tests.finetune.train.conftest import (
    add_legacy_profile_keys,
    rewrite_as_previous_format_manifests,
)

CREATED_AT = datetime(2026, 12, 2, 12, 0, tzinfo=timezone(timedelta(hours=9)))
FILE_SHA256 = "a" * 64
EXAMPLES_SHA256 = "e" * 64
SELECTED_ROW_NUMBERS = [7, 2, 5, 9]


class ActualConfigChanges(TypedDict, total=False):
    data_seed: int
    micro_batch_size: int
    training_max_length: int


class DatasetManifestChanges(TypedDict, total=False):
    file_sha256: str
    training_examples_sha256: str
    dataset_type: str
    dataset_version: str | None
    field_mapping: dict[str, str]
    include_over_limit_samples: bool
    prompt_version: str
    system_instruction_sha256: str


def build_run_manifest(
    actual_config: ActualConfig, selected_row_numbers: list[int]
) -> RunManifest:
    return RunManifest(
        experiment_id="lora-sft-raw_test-initial-20261202T030000Z",
        dataset_manifest=DATASET_MANIFEST_FILENAME,
        train_samples=len(selected_row_numbers),
        selected_row_numbers=selected_row_numbers,
        model_id="Qwen/Qwen3-14B",
        model_revision=None,
        weight_repo_id=None,
        weight_revision=None,
        framework="unsloth",
        training_method="8bit LoRA SFT",
        quantization={"quant_type": "nf4"},
        requested_config=actual_config,
        actual_config=actual_config,
        environment={},
        training_steps=None,
        peak_vram_gib=None,
        peak_vram_basis=None,
        training_time_seconds=None,
        final_loss=None,
        checkpoint_path=None,
        status="pending",
        failure_stage=None,
        huggingface_repo_id=None,
        huggingface_branch=None,
        huggingface_commit_sha=None,
        upload_status="not_run",
        hub_reload_status="not_run",
        base_weights_restore_status="not_run",
        restored_weight_repo_id=None,
        restored_weight_revision=None,
        pipeline_checks={},
        updated_at=format_utc_timestamp(CREATED_AT),
    )


@pytest.fixture
def run_directory(
    tmp_path: Path, sft_settings: SftRunSettings
) -> tuple[Path, ActualConfig]:
    actual_config = build_actual_config(
        sft_settings, build_train_profile(sft_settings), sft_settings.max_total_tokens
    )
    dataset_manifest = build_dataset_manifest(
        sft_settings,
        FILE_SHA256,
        DatasetRowSummary(
            total_samples=5,
            valid_samples=4,
            excluded_rows=[
                ExcludedRow(row_number=3, record_id=None, reason="x", token_count=None)
            ],
            over_limit_rows=[],
        ),
        CREATED_AT,
        EXAMPLES_SHA256,
    )
    write_json_atomically(tmp_path / DATASET_MANIFEST_FILENAME, dataset_manifest)
    write_json_atomically(
        tmp_path / RUN_MANIFEST_FILENAME,
        build_run_manifest(actual_config, SELECTED_ROW_NUMBERS),
    )
    return tmp_path, actual_config


def read_recorded_dataset_manifest(run_dir: Path) -> DatasetManifest:
    return read_dataset_manifest(run_dir / DATASET_MANIFEST_FILENAME)


def read_manifest_bytes(run_dir: Path) -> list[bytes]:
    return [
        (run_dir / name).read_bytes()
        for name in (DATASET_MANIFEST_FILENAME, RUN_MANIFEST_FILENAME)
    ]


def test_format_utc_timestamp_converts_to_utc() -> None:
    assert format_utc_timestamp(CREATED_AT) == "2026-12-02T03:00:00+00:00"


def test_write_json_atomically_replaces_file_and_leaves_no_temporary_files(
    tmp_path: Path,
) -> None:
    target_path = tmp_path / "nested" / "manifest.json"

    write_json_atomically(target_path, {"이름": "첫 번째"})
    write_json_atomically(target_path, {"이름": "두 번째"})

    assert json.loads(target_path.read_text(encoding="utf-8")) == {"이름": "두 번째"}
    assert "두 번째" in target_path.read_text(encoding="utf-8")
    assert [path.name for path in target_path.parent.iterdir()] == ["manifest.json"]


def test_write_json_atomically_keeps_previous_file_on_invalid_payload(
    tmp_path: Path,
) -> None:
    target_path = tmp_path / "manifest.json"
    write_json_atomically(target_path, {"loss": 1.5})
    previous_bytes = target_path.read_bytes()

    with pytest.raises(ValueError):
        write_json_atomically(target_path, {"loss": float("nan")})

    assert target_path.read_bytes() == previous_bytes
    assert [path.name for path in tmp_path.iterdir()] == ["manifest.json"]


def test_build_dataset_manifest_records_counts_and_checks_total(
    sft_settings: SftRunSettings,
) -> None:
    excluded_rows = [
        ExcludedRow(
            row_number=4,
            record_id="q-4",
            reason="token_limit: 합산 5000 토큰 > 상한 4096",
            token_count=5000,
        )
    ]
    over_limit_rows = [
        OverLimitRow(row_number=4, record_id="q-4", token_count=5000, included=False)
    ]

    mapped_settings = dataclasses.replace(
        sft_settings, field_mapping={"answer": "reference_answer"}
    )
    dataset_manifest = build_dataset_manifest(
        mapped_settings,
        FILE_SHA256,
        DatasetRowSummary(9, 8, excluded_rows, over_limit_rows),
        CREATED_AT,
        EXAMPLES_SHA256,
    )

    assert dataset_manifest["dataset_name"] == "FinDartBench"
    assert dataset_manifest["dataset_source"] == "davidkim205/FinDartBench"
    assert dataset_manifest["dataset_version"] is None
    assert dataset_manifest["excluded_samples"] == 1
    assert dataset_manifest["required_fields"] == [
        "context",
        "question",
        "reference_answer",
    ]
    assert dataset_manifest["created_at"] == "2026-12-02T03:00:00+00:00"
    assert dataset_manifest["field_mapping"] == {"answer": "reference_answer"}
    assert dataset_manifest["training_examples_sha256"] == EXAMPLES_SHA256
    assert dataset_manifest["excluded_rows"] == excluded_rows
    assert dataset_manifest.get("over_limit_rows") == over_limit_rows
    assert dataset_manifest.get("include_over_limit_samples") is True
    assert dataset_manifest.get("prompt_version") == PROMPT_VERSION
    assert dataset_manifest.get("system_instruction_sha256") == (
        compute_system_instruction_sha256()
    )


def test_build_dataset_manifest_rejects_counts_not_matching_total(
    sft_settings: SftRunSettings,
) -> None:
    excluded_rows = [
        ExcludedRow(
            row_number=4,
            record_id="q-4",
            reason="token_limit: 합산 5000 토큰 > 상한 4096",
            token_count=5000,
        )
    ]

    with pytest.raises(ValueError, match="전체 10"):
        build_dataset_manifest(
            sft_settings,
            FILE_SHA256,
            DatasetRowSummary(10, 8, excluded_rows, []),
            CREATED_AT,
            EXAMPLES_SHA256,
        )


def test_read_manifests_reject_missing_fields_and_non_objects(
    tmp_path: Path, run_directory: tuple[Path, ActualConfig]
) -> None:
    run_dir, _ = run_directory
    assert (
        read_dataset_manifest(run_dir / DATASET_MANIFEST_FILENAME)["valid_samples"] == 4
    )
    assert read_run_manifest(run_dir / RUN_MANIFEST_FILENAME)["status"] == "pending"
    (tmp_path / "partial.json").write_text('{"file_sha256": "a"}', encoding="utf-8")
    (tmp_path / "array.json").write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="total_samples"):
        read_dataset_manifest(tmp_path / "partial.json")
    with pytest.raises(TypeError, match="JSON 객체"):
        read_run_manifest(tmp_path / "array.json")


def test_update_run_manifest_applies_changes_and_rejects_unknown_fields(
    run_directory: tuple[Path, ActualConfig],
) -> None:
    run_dir, _ = run_directory
    run_manifest_path = run_dir / RUN_MANIFEST_FILENAME

    updated_manifest = update_run_manifest(
        run_manifest_path, {"status": "running", "training_steps": 2}
    )

    assert read_run_manifest(run_manifest_path) == updated_manifest
    assert updated_manifest["training_steps"] == 2
    assert updated_manifest["updated_at"] != format_utc_timestamp(CREATED_AT)
    previous_bytes = run_manifest_path.read_bytes()
    with pytest.raises(KeyError, match="stauts"):
        update_run_manifest(run_manifest_path, {"stauts": "completed"})
    assert run_manifest_path.read_bytes() == previous_bytes


def test_validate_resume_inputs_accepts_identical_inputs(
    run_directory: tuple[Path, ActualConfig],
) -> None:
    run_dir, actual_config = run_directory

    validate_resume_inputs(
        run_dir,
        read_recorded_dataset_manifest(run_dir),
        SELECTED_ROW_NUMBERS,
        actual_config,
    )


@pytest.mark.parametrize(
    ("dataset_changes", "selected_row_numbers", "config_changes", "expected_message"),
    [
        ({"file_sha256": "b" * 64}, SELECTED_ROW_NUMBERS, {}, "file_sha256"),
        (
            {"training_examples_sha256": "f" * 64},
            SELECTED_ROW_NUMBERS,
            {},
            "training_examples_sha256",
        ),
        (
            {"field_mapping": {"answer": "reference_answer"}},
            SELECTED_ROW_NUMBERS,
            {},
            "field_mapping",
        ),
        ({"dataset_type": "curated"}, SELECTED_ROW_NUMBERS, {}, "dataset_type"),
        ({"dataset_version": "v2"}, SELECTED_ROW_NUMBERS, {}, "dataset_version"),
        ({}, [2, 7, 5, 9], {}, "0 번째 위치"),
        ({}, [7, 2, 5], {}, "기록 4 행 / 현재 3 행"),
        ({}, SELECTED_ROW_NUMBERS, {"data_seed": 1}, "actual_config.data_seed"),
        ({}, SELECTED_ROW_NUMBERS, {"micro_batch_size": 4}, "micro_batch_size"),
        (
            {"include_over_limit_samples": False},
            SELECTED_ROW_NUMBERS,
            {},
            "include_over_limit_samples: 기록 True / 현재 False",
        ),
        (
            {"prompt_version": "v0"},
            SELECTED_ROW_NUMBERS,
            {},
            f"prompt_version: 기록 {PROMPT_VERSION!r} / 현재 'v0'",
        ),
        (
            {"system_instruction_sha256": "0" * 64},
            SELECTED_ROW_NUMBERS,
            {},
            "system_instruction_sha256",
        ),
        (
            {},
            SELECTED_ROW_NUMBERS,
            {"training_max_length": 4097},
            "actual_config.training_max_length: 기록 4096 / 현재 4097",
        ),
    ],
)
def test_validate_resume_inputs_blocks_mismatch_without_touching_manifests(
    run_directory: tuple[Path, ActualConfig],
    dataset_changes: DatasetManifestChanges,
    selected_row_numbers: list[int],
    config_changes: ActualConfigChanges,
    expected_message: str,
) -> None:
    run_dir, actual_config = run_directory
    manifest_bytes_before = read_manifest_bytes(run_dir)

    with pytest.raises(ResumeMismatchError, match=expected_message):
        validate_resume_inputs(
            run_dir,
            {**read_recorded_dataset_manifest(run_dir), **dataset_changes},
            selected_row_numbers,
            {**actual_config, **config_changes},
        )

    assert read_manifest_bytes(run_dir) == manifest_bytes_before


def test_validate_resume_inputs_lists_every_difference(
    run_directory: tuple[Path, ActualConfig],
) -> None:
    run_dir, actual_config = run_directory

    with pytest.raises(ResumeMismatchError) as raised:
        validate_resume_inputs(
            run_dir,
            {**read_recorded_dataset_manifest(run_dir), "file_sha256": "b" * 64},
            [9],
            {**actual_config, "seed": 1},
        )

    assert all(
        name in str(raised.value)
        for name in ("file_sha256", "selected_row_numbers", "seed")
    )


def test_check_resume_rejects_changed_selection_reports_blocked_and_preserved(
    run_directory: tuple[Path, ActualConfig],
) -> None:
    run_dir, actual_config = run_directory
    manifest_bytes_before = read_manifest_bytes(run_dir)

    rejection_check = check_resume_rejects_changed_selection(
        run_dir,
        read_recorded_dataset_manifest(run_dir),
        SELECTED_ROW_NUMBERS,
        actual_config,
    )

    assert rejection_check == {
        "passed": True,
        "reordered_selection_blocked": True,
        "reduced_selection_blocked": True,
        "manifests_unchanged": True,
    }
    assert read_manifest_bytes(run_dir) == manifest_bytes_before


def test_validate_resume_inputs_ignores_legacy_profile_keys_without_rewriting(
    run_directory: tuple[Path, ActualConfig],
) -> None:
    run_dir, actual_config = run_directory
    add_legacy_profile_keys(run_dir)
    manifest_bytes_before = read_manifest_bytes(run_dir)

    validate_resume_inputs(
        run_dir,
        read_recorded_dataset_manifest(run_dir),
        SELECTED_ROW_NUMBERS,
        actual_config,
    )

    assert (
        "profile_label"
        in read_run_manifest(run_dir / "run_manifest.json")["actual_config"]
    )
    assert read_manifest_bytes(run_dir) == manifest_bytes_before


def test_validate_resume_inputs_explains_previous_format_without_rewriting(
    run_directory: tuple[Path, ActualConfig],
) -> None:
    run_dir, actual_config = run_directory
    current_dataset_manifest = read_recorded_dataset_manifest(run_dir)
    rewrite_as_previous_format_manifests(run_dir)
    manifest_bytes_before = read_manifest_bytes(run_dir)

    with pytest.raises(ResumeMismatchError) as raised:
        validate_resume_inputs(
            run_dir, current_dataset_manifest, SELECTED_ROW_NUMBERS, actual_config
        )

    assert "over_limit_rows" not in read_recorded_dataset_manifest(run_dir)
    assert all(
        reason in str(raised.value)
        for reason in (
            "include_over_limit_samples: 기록 None / 현재 True",
            f"prompt_version: 기록 None / 현재 {PROMPT_VERSION!r}",
            "system_instruction_sha256: 기록 None / 현재 '",
            "actual_config.training_max_length: 기록 None / 현재 4096",
        )
    )
    assert read_manifest_bytes(run_dir) == manifest_bytes_before
