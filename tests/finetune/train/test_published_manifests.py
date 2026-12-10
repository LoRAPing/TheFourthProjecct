import dataclasses
import json
from pathlib import Path

import pytest

from kant4.finetune.train.jsonl_source import JsonValue, compute_file_sha256
from kant4.finetune.train.manifests import (
    DatasetManifest,
    PipelineCheck,
    RunManifest,
    read_dataset_manifest,
    read_run_manifest,
    update_run_manifest,
)
from kant4.finetune.train.published_manifests import (
    PUBLISHED_DATASET_MANIFEST_KEYS,
    PUBLISHED_RUN_MANIFEST_KEYS,
    build_published_check,
    build_published_dataset_manifest,
    build_published_run_manifest,
    pick_allowed_values,
)
from kant4.finetune.train.session_check import SessionReport
from kant4.finetune.train.settings import SftRunSettings, build_train_profile
from kant4.finetune.train.smoke_pipeline import (
    RunPaths,
    prepare_training_data,
    record_pipeline_check,
    start_run,
)
from tests.finetune.train.conftest import (
    SMOKE_SOURCE,
    build_index_chunk,
    write_index_chunks_file,
)
from tests.finetune.train.fakes import FakeQwenTokenizer

COMMIT_SHA = "c" * 40
GENERATED_ANSWER_TEXT = "모델이 생성한 답변 문장"
LOCAL_ONLY_RUN_KEYS = (
    "checkpoint_path",
    "upload_status",
    "hub_reload_status",
    "base_weights_restore_status",
    "restored_weight_repo_id",
    "restored_weight_revision",
)
PUBLISHED_EXCLUDED_ROW_KEYS = {"row_number", "record_id", "reason_code", "token_count"}


@pytest.fixture
def run_paths(
    smoke_settings: SftRunSettings,
    fake_tokenizer: FakeQwenTokenizer,
    session_report_stub: SessionReport,
) -> RunPaths:
    prepared = prepare_training_data(smoke_settings, fake_tokenizer)
    return start_run(
        smoke_settings,
        prepared,
        build_train_profile(smoke_settings),
        session_report_stub,
    )


def read_published_run_manifest(run_paths: RunPaths) -> RunManifest:
    update_run_manifest(
        run_paths.run_manifest_path,
        {
            "checkpoint_path": str(run_paths.checkpoint_dir / "checkpoint-3"),
            "huggingface_commit_sha": COMMIT_SHA,
            "upload_status": "passed",
        },
    )
    record_pipeline_check(
        run_paths.run_manifest_path,
        "local_reload_generation",
        "passed",
        {"prompt_length": 10, "answer_text": GENERATED_ANSWER_TEXT, "input_ids": [7]},
    )
    return read_run_manifest(run_paths.run_manifest_path)


def test_pick_allowed_values_keeps_only_listed_keys_that_exist() -> None:
    assert pick_allowed_values({"a": 1, "b": "비밀", "c": None}, ("a", "c", "z")) == {
        "a": 1,
        "c": None,
    }


@pytest.mark.parametrize(
    ("check_name", "check", "expected"),
    [
        (
            "local_reload_generation",
            PipelineCheck(
                status="passed",
                detail={"prompt_length": 10, "answer_text": GENERATED_ANSWER_TEXT},
            ),
            {"status": "passed", "detail": {"prompt_length": 10}},
        ),
        (
            "hub_reload_generation",
            PipelineCheck(status="failed", detail={"answer_text": "답"}),
            {"status": "failed"},
        ),
        (
            "template_alignment",
            PipelineCheck(status="passed", detail="문장"),
            {"status": "passed"},
        ),
    ],
)
def test_build_published_check_keeps_allowed_detail_keys_only(
    check_name: str, check: PipelineCheck, expected: dict[str, object]
) -> None:
    assert build_published_check(check_name, check) == expected


def test_build_published_run_manifest_drops_paths_text_and_local_statuses(
    run_paths: RunPaths,
) -> None:
    run_manifest = read_published_run_manifest(run_paths)

    published_manifest = build_published_run_manifest(run_manifest)

    allowed_keys = {
        *PUBLISHED_RUN_MANIFEST_KEYS,
        "dataset_manifest",
        "checkpoint_name",
        "environment",
        "pipeline_checks",
        "huggingface_commit_sha",
    }
    assert set(published_manifest) <= allowed_keys
    assert not set(published_manifest) & set(LOCAL_ONLY_RUN_KEYS)
    assert published_manifest["huggingface_commit_sha"] is None
    assert published_manifest["checkpoint_name"] == "checkpoint-3"
    assert published_manifest["dataset_manifest"] == "dataset_manifest.json"
    assert str(run_paths.run_dir) not in str(published_manifest)
    assert GENERATED_ANSWER_TEXT not in str(published_manifest)


def test_build_published_run_manifest_keeps_null_checkpoint_name(
    run_paths: RunPaths,
) -> None:
    published_manifest = build_published_run_manifest(
        read_run_manifest(run_paths.run_manifest_path)
    )

    assert published_manifest["checkpoint_name"] is None


def read_published_reason_codes(published_rows: JsonValue) -> list[JsonValue]:
    assert isinstance(published_rows, list)
    reason_codes: list[JsonValue] = []
    for published_row in published_rows:
        assert isinstance(published_row, dict)
        assert set(published_row) == PUBLISHED_EXCLUDED_ROW_KEYS
        reason_codes.append(published_row["reason_code"])
    return reason_codes


def read_local_reason_codes(dataset_manifest: DatasetManifest) -> list[str]:
    return [
        excluded_row["reason"].partition(":")[0]
        for excluded_row in dataset_manifest["excluded_rows"]
    ]


def test_build_published_dataset_manifest_keeps_file_name_and_reason_codes(
    run_paths: RunPaths,
) -> None:
    dataset_manifest = read_dataset_manifest(run_paths.dataset_manifest_path)

    published_manifest = build_published_dataset_manifest(dataset_manifest)

    assert set(published_manifest) <= {
        *PUBLISHED_DATASET_MANIFEST_KEYS,
        "source_file_name",
        "excluded_rows",
    }
    assert published_manifest["source_file_name"] == "raw_test.jsonl"
    assert "source_path" not in published_manifest
    assert read_published_reason_codes(published_manifest["excluded_rows"]) == (
        read_local_reason_codes(dataset_manifest)
    )
    assert {"parse_error", "missing_fields", "token_limit"} <= set(
        read_local_reason_codes(dataset_manifest)
    )


def test_build_published_dataset_manifest_keeps_index_hash_and_name_without_path(
    tmp_path: Path,
    smoke_settings: SftRunSettings,
    fake_tokenizer: FakeQwenTokenizer,
    session_report_stub: SessionReport,
) -> None:
    private_index_dir = tmp_path / "drive_only_index_dir"
    private_index_dir.mkdir()
    index_path = write_index_chunks_file(
        private_index_dir / "findart.json",
        [build_index_chunk(SMOKE_SOURCE, 0, "### 다른 본문")],
    )
    indexed_settings = dataclasses.replace(
        smoke_settings, index_chunks_path=str(index_path)
    )
    indexed_run_paths = start_run(
        indexed_settings,
        prepare_training_data(indexed_settings, fake_tokenizer),
        build_train_profile(indexed_settings),
        session_report_stub,
    )
    dataset_manifest = read_dataset_manifest(indexed_run_paths.dataset_manifest_path)

    published_manifest = build_published_dataset_manifest(dataset_manifest)

    assert dataset_manifest.get("index_chunks_path") == str(index_path)
    assert "index_chunks_path" not in published_manifest
    assert "drive_only_index_dir" not in json.dumps(
        published_manifest, ensure_ascii=False
    )
    assert published_manifest["index_chunks_file_name"] == "findart.json"
    assert published_manifest["index_chunks_sha256"] == compute_file_sha256(index_path)
    assert published_manifest["index_chunk_count"] == 1
    assert published_manifest["training_stage"] == "smoke"
    assert published_manifest["source_status_counts"] == dataset_manifest.get(
        "source_status_counts"
    )
    assert published_manifest["source_status_rows"] == dataset_manifest.get(
        "source_status_rows"
    )
