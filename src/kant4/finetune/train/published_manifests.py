from collections.abc import Mapping
from pathlib import Path
from typing import cast

from .jsonl_source import JsonObject, JsonValue
from .manifests import (
    DATASET_MANIFEST_FILENAME,
    DatasetManifest,
    PipelineCheck,
    RunManifest,
)

PUBLISHED_RUN_MANIFEST_KEYS = (
    "experiment_id",
    "train_samples",
    "selected_row_numbers",
    "model_id",
    "model_revision",
    "weight_repo_id",
    "weight_revision",
    "framework",
    "training_method",
    "quantization",
    "requested_config",
    "actual_config",
    "training_steps",
    "peak_vram_gib",
    "peak_vram_basis",
    "training_time_seconds",
    "final_loss",
    "status",
    "failure_stage",
    "huggingface_repo_id",
    "huggingface_branch",
    "updated_at",
)
PUBLISHED_ENVIRONMENT_KEYS = (
    "checked_at",
    "gpu_name",
    "is_l4",
    "bf16_supported",
    "vram",
    "python_version",
    "torch_version",
    "cuda_build",
    "nvidia_driver_version",
    "library_versions",
    "available_ram_gib",
    "drive_required",
    "drive_mounted",
)
PUBLISHED_CHECK_DETAIL_KEYS: dict[str, tuple[str, ...]] = {
    "template_alignment": (
        "passed",
        "prompt_matches_inference",
        "full_render_starts_with_example",
        "first_mismatch_index",
        "prompt_length",
        "example_length",
        "thinking_flag_applied",
    ),
    "valid_sample_count": ("valid_samples", "train_samples", "min_valid_samples"),
    "long_sample_in_first_batch": (
        "row_number",
        "token_count",
        "min_tokens",
        "max_total_tokens",
    ),
    "base_weights_8bit_frozen": (
        "load_in_8bit",
        "load_in_4bit",
        "linear_8bit_module_count",
        "int8_weight_module_count",
        "trainable_parameters",
        "total_parameters",
        "trainable_tensor_count",
        "only_lora_trainable",
    ),
    "first_optimizer_step": (
        "outcome",
        "global_step",
        "final_loss",
        "first_step_passed",
        "training_time_seconds",
    ),
    "trainer_batch_preserved": (
        "batch_rows",
        "micro_batch_size",
        "failed_row_positions",
    ),
    "resume_global_step": (
        "outcome",
        "global_step",
        "final_loss",
        "total_steps",
        "base_weights_match",
    ),
    "resume_rejects_changed_selection": (
        "passed",
        "reordered_selection_blocked",
        "reduced_selection_blocked",
        "manifests_unchanged",
    ),
    "local_reload_generation": (
        "prompt_length",
        "max_new_tokens",
        "generated_token_count",
        "stopped_by_end_token",
        "rag_json_valid",
        "base_weights_restore_status",
    ),
}
PUBLISHED_DATASET_MANIFEST_KEYS = (
    "dataset_name",
    "dataset_source",
    "dataset_version",
    "dataset_type",
    "file_sha256",
    "field_mapping",
    "training_examples_sha256",
    "total_samples",
    "valid_samples",
    "excluded_samples",
    "required_fields",
    "max_total_tokens",
    "include_over_limit_samples",
    "over_limit_rows",
    "prompt_version",
    "system_instruction_sha256",
    "clarification_message_sha256",
    "conversation_turn_counts",
    "context_header_origins",
    "training_stage",
    "index_chunks_file_name",
    "index_chunks_sha256",
    "index_chunk_count",
    "source_status_counts",
    "source_status_rows",
    "created_at",
)
REASON_CODE_SEPARATOR = ":"


def pick_allowed_values(
    values: Mapping[str, JsonValue], allowed_keys: tuple[str, ...]
) -> JsonObject:
    return {key: values[key] for key in allowed_keys if key in values}


def build_published_check(check_name: str, check: PipelineCheck) -> JsonObject:
    check_detail = check["detail"]
    published_check: JsonObject = {"status": check["status"]}
    allowed_detail_keys = PUBLISHED_CHECK_DETAIL_KEYS.get(check_name, ())
    if allowed_detail_keys and isinstance(check_detail, dict):
        published_check["detail"] = pick_allowed_values(
            check_detail, allowed_detail_keys
        )
    return published_check


def build_published_run_manifest(run_manifest: RunManifest) -> JsonObject:
    manifest_values = cast(Mapping[str, JsonValue], run_manifest)
    checkpoint_path = run_manifest["checkpoint_path"]
    published_manifest = pick_allowed_values(
        manifest_values, PUBLISHED_RUN_MANIFEST_KEYS
    )
    published_manifest.update(
        dataset_manifest=DATASET_MANIFEST_FILENAME,
        checkpoint_name=None if checkpoint_path is None else Path(checkpoint_path).name,
        environment=pick_allowed_values(
            run_manifest["environment"], PUBLISHED_ENVIRONMENT_KEYS
        ),
        pipeline_checks={
            check_name: build_published_check(check_name, check)
            for check_name, check in run_manifest["pipeline_checks"].items()
        },
        huggingface_commit_sha=None,
    )
    return published_manifest


def build_published_dataset_manifest(dataset_manifest: DatasetManifest) -> JsonObject:
    manifest_values = cast(Mapping[str, JsonValue], dataset_manifest)
    published_manifest = pick_allowed_values(
        manifest_values, PUBLISHED_DATASET_MANIFEST_KEYS
    )
    published_manifest.update(
        source_file_name=Path(dataset_manifest["source_path"]).name,
        excluded_rows=[
            {
                "row_number": excluded_row["row_number"],
                "record_id": excluded_row["record_id"],
                "reason_code": excluded_row["reason"].partition(REASON_CODE_SEPARATOR)[
                    0
                ],
                "token_count": excluded_row["token_count"],
            }
            for excluded_row in dataset_manifest["excluded_rows"]
        ],
    )
    return published_manifest
