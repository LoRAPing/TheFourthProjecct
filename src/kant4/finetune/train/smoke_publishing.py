import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from huggingface_hub import HfApi
from transformers import PreTrainedTokenizerBase

from .answer_generation import (
    GenerationResult,
    ReloadedGeneration,
    choose_generation_row,
    generate_with_saved_adapter,
)
from .hub_publishing import (
    configure_hub_timeout,
    download_model_snapshot,
    find_missing_final_model_files,
    read_hub_token,
    redact_secret,
    upload_folder_as_one_commit,
    verify_private_repo_branch,
)
from .hub_staging import HUB_UPLOAD_PATTERNS, StagedHubFolder, stage_hub_folder
from .jsonl_source import JsonValue
from .manifests import (
    CheckStatus,
    RestoreStatus,
    RunManifest,
    read_run_manifest,
    update_run_manifest,
)
from .model_setup import (
    TrainingSession,
    WeightIdentity,
    judge_base_weights_restore,
    release_gpu_memory,
    require_session_model,
)
from .settings import SftRunSettings
from .sft_training import summarize_exception
from .smoke_pipeline import (
    PreparedData,
    RunPaths,
    convert_passed_to_check_status,
    record_pipeline_check,
)

RELOAD_STATUS_LABELS: dict[CheckStatus, str] = {
    "passed": "성공",
    "failed": "실패",
    "not_run": "미실행",
    "unverified": "미확인",
}
RESTORE_STATUS_LABELS: dict[RestoreStatus, str] = {
    "passed": "통과",
    "unverified": "미확인",
    "mismatch": "불일치",
    "not_run": "미실행",
}


HUB_TARGET_SETTING_NAMES = ("hub_repo_id", "hub_branch")
HUB_STAGING_DIR_PREFIX = "hub-staging-"


class IncompleteRunExportError(Exception):
    pass


@dataclass(frozen=True)
class HubSkipped:
    reason: str


@dataclass(frozen=True)
class HubPublishResult:
    commit_sha: str
    published_files: list[str]
    training_log_source: str


@dataclass(frozen=True)
class HubReloadResult:
    commit_sha: str
    hub_reload_status: CheckStatus
    base_weights_restore_status: RestoreStatus
    restored_weight_identity: WeightIdentity
    generation: GenerationResult
    summary_line: str


def list_missing_hub_target_settings(settings: SftRunSettings) -> list[str]:
    hub_target_values = {
        "hub_repo_id": settings.hub_repo_id,
        "hub_branch": settings.hub_branch,
    }
    return [
        setting_name
        for setting_name in HUB_TARGET_SETTING_NAMES
        if not (hub_target_values[setting_name] or "").strip()
    ]


def is_hub_target_configured(settings: SftRunSettings) -> bool:
    return not list_missing_hub_target_settings(settings)


def describe_hub_skip_reason(settings: SftRunSettings, action: str) -> str:
    missing_names = "·".join(list_missing_hub_target_settings(settings))
    return (
        f"1번 설정 셀의 {missing_names} 가 비어 있어 {action} 을 건너뛴다. "
        "비공개 저장소와 브랜치를 적은 뒤 이 셀을 다시 실행한다."
    )


def describe_reload_outcome(
    hub_reload_status: CheckStatus, restore_status: RestoreStatus
) -> str:
    return (
        f"어댑터 재로드·생성 {RELOAD_STATUS_LABELS[hub_reload_status]} / "
        f"동일 기반 가중치 복원 {RESTORE_STATUS_LABELS[restore_status]}"
    )


def judge_generation_status(generation: GenerationResult) -> CheckStatus:
    if generation["answer_text"]:
        return "passed"
    return "not_run" if generation["skip_reason"] else "failed"


def judge_rag_json_status(generation: GenerationResult) -> CheckStatus:
    rag_json_valid = generation["rag_json_valid"]
    if rag_json_valid is None:
        return "not_run"
    return convert_passed_to_check_status(rag_json_valid)


def read_trained_weight_identity(run_manifest: RunManifest) -> WeightIdentity:
    return WeightIdentity(
        run_manifest["weight_repo_id"], run_manifest["weight_revision"]
    )


def require_completed_run(run_paths: RunPaths, action: str) -> RunManifest:
    run_manifest = read_run_manifest(run_paths.run_manifest_path)
    training_steps = run_manifest["training_steps"]
    total_steps = run_manifest["actual_config"]["total_steps"]
    if (
        run_manifest["status"] != "completed"
        or training_steps is None
        or training_steps < total_steps
    ):
        raise IncompleteRunExportError(
            f"{run_paths.run_dir} 의 학습이 끝나지 않아 {action} 을 하지 않는다 "
            f"(status={run_manifest['status']}, "
            f"training_steps={training_steps}/{total_steps}, "
            f"failure_stage={run_manifest['failure_stage']}). "
            "9번 셀(재개)의 결과와 run_manifest.json 을 확인한다."
        )
    return run_manifest


def save_final_adapter(
    session: TrainingSession, tokenizer: PreTrainedTokenizerBase, run_paths: RunPaths
) -> str:
    require_completed_run(run_paths, "최종 어댑터 저장")
    final_model = require_session_model(session)
    final_model.save_pretrained(str(run_paths.final_adapter_dir))
    tokenizer.save_pretrained(str(run_paths.final_adapter_dir))
    missing_files = find_missing_final_model_files(run_paths.final_adapter_dir)
    record_pipeline_check(
        run_paths.run_manifest_path,
        "final_adapter_saved",
        convert_passed_to_check_status(not missing_files),
        {
            "final_adapter_dir": str(run_paths.final_adapter_dir),
            "missing_files": cast(JsonValue, missing_files),
        },
    )
    return str(run_paths.final_adapter_dir)


def verify_local_reload(
    settings: SftRunSettings, run_paths: RunPaths, prepared: PreparedData
) -> GenerationResult:
    generation_row = choose_generation_row(prepared.ordered_rows)
    reloaded = generate_with_saved_adapter(
        settings, run_paths.final_adapter_dir, generation_row.record
    )
    release_gpu_memory()
    restore_status = judge_base_weights_restore(
        read_trained_weight_identity(read_run_manifest(run_paths.run_manifest_path)),
        reloaded.weight_identity,
    )
    record_pipeline_check(
        run_paths.run_manifest_path,
        "local_reload_generation",
        judge_generation_status(reloaded.generation),
        {
            **cast(dict[str, JsonValue], reloaded.generation),
            "row_number": generation_row.row_number,
            "reloaded_weight_repo_id": reloaded.weight_identity.repo_id,
            "reloaded_weight_revision": reloaded.weight_identity.revision,
            "base_weights_restore_status": restore_status,
        },
    )
    record_pipeline_check(
        run_paths.run_manifest_path,
        "local_reload_rag_json",
        judge_rag_json_status(reloaded.generation),
        {
            "row_number": generation_row.row_number,
            "rag_json_error": reloaded.generation["rag_json_error"],
        },
    )
    return reloaded.generation


def _record_upload_failure(
    run_paths: RunPaths, upload_stage: str, error: Exception, hub_token: str
) -> None:
    update_run_manifest(run_paths.run_manifest_path, {"upload_status": "failed"})
    record_pipeline_check(
        run_paths.run_manifest_path,
        "hub_upload",
        "failed",
        {
            "failure_stage": upload_stage,
            "error": redact_secret(summarize_exception(error), hub_token),
        },
    )


def _upload_staged_folder(
    settings: SftRunSettings, run_paths: RunPaths, hub_token: str, staging_dir: Path
) -> tuple[StagedHubFolder, bool, str]:
    repo_id = str(settings.hub_repo_id)
    branch = str(settings.hub_branch)
    upload_stage = "stage_files"
    try:
        staged_folder = stage_hub_folder(run_paths, staging_dir)
        upload_stage = "verify_target"
        hub_api = HfApi(token=hub_token)
        target_report = verify_private_repo_branch(hub_api, repo_id, branch)
        upload_stage = "upload"
        commit_sha = upload_folder_as_one_commit(
            hub_api,
            target_report,
            staged_folder.folder_path,
            HUB_UPLOAD_PATTERNS,
            f"{run_paths.run_id} 최종 어댑터·토크나이저·매니페스트·학습 로그",
        )
    except Exception as error:
        _record_upload_failure(run_paths, upload_stage, error, hub_token)
        raise
    return staged_folder, target_report.branch_created, commit_sha


def _upload_with_failure_record(
    settings: SftRunSettings, run_paths: RunPaths, hub_token: str
) -> HubPublishResult:
    with tempfile.TemporaryDirectory(prefix=HUB_STAGING_DIR_PREFIX) as staging_root:
        staged_folder, branch_created, commit_sha = _upload_staged_folder(
            settings, run_paths, hub_token, Path(staging_root)
        )
    record_pipeline_check(
        run_paths.run_manifest_path,
        "hub_upload",
        "passed",
        {
            "branch_created": branch_created,
            "commit_sha": commit_sha,
            "published_files": cast(JsonValue, staged_folder.file_names),
            "training_log_source": staged_folder.training_log_source,
        },
    )
    return HubPublishResult(
        commit_sha=commit_sha,
        published_files=staged_folder.file_names,
        training_log_source=staged_folder.training_log_source,
    )


def publish_to_hub(
    settings: SftRunSettings, run_paths: RunPaths
) -> HubPublishResult | HubSkipped:
    if not is_hub_target_configured(settings):
        return HubSkipped(reason=describe_hub_skip_reason(settings, "Hub 게시"))
    require_completed_run(run_paths, "Hub 업로드")
    configure_hub_timeout(settings.hub_timeout_seconds)
    hub_token = read_hub_token(settings.hub_token_secret_name)
    update_run_manifest(
        run_paths.run_manifest_path,
        {
            "huggingface_repo_id": settings.hub_repo_id,
            "huggingface_branch": settings.hub_branch,
            "huggingface_commit_sha": None,
            "upload_status": "not_run",
        },
    )
    publish_result = _upload_with_failure_record(settings, run_paths, hub_token)
    update_run_manifest(
        run_paths.run_manifest_path,
        {
            "huggingface_commit_sha": publish_result.commit_sha,
            "upload_status": "passed",
        },
    )
    return publish_result


def _read_uploaded_commit(run_manifest: RunManifest) -> tuple[str, str]:
    repo_id = run_manifest["huggingface_repo_id"]
    commit_sha = run_manifest["huggingface_commit_sha"]
    if repo_id is None or commit_sha is None:
        raise ValueError(
            "run_manifest 에 업로드한 저장소·커밋 SHA 가 없다. "
            "Hub 업로드 셀을 먼저 실행한다."
        )
    return repo_id, commit_sha


def _reload_with_failure_record(
    settings: SftRunSettings,
    run_paths: RunPaths,
    prepared: PreparedData,
    repo_id: str,
    commit_sha: str,
) -> ReloadedGeneration:
    hub_token = read_hub_token(settings.hub_token_secret_name)
    try:
        downloaded_dir = download_model_snapshot(
            repo_id,
            commit_sha,
            hub_token,
            run_paths.hub_download_dir,
            settings.hub_timeout_seconds,
        )
        return generate_with_saved_adapter(
            settings,
            downloaded_dir,
            choose_generation_row(prepared.ordered_rows).record,
        )
    except Exception as error:
        update_run_manifest(
            run_paths.run_manifest_path, {"hub_reload_status": "failed"}
        )
        record_pipeline_check(
            run_paths.run_manifest_path,
            "hub_reload_generation",
            "failed",
            {
                "commit_sha": commit_sha,
                "error": redact_secret(summarize_exception(error), hub_token),
            },
        )
        raise


def _record_hub_reload(
    run_paths: RunPaths,
    run_manifest: RunManifest,
    commit_sha: str,
    reloaded: ReloadedGeneration,
) -> HubReloadResult:
    hub_reload_status = judge_generation_status(reloaded.generation)
    restore_status = judge_base_weights_restore(
        read_trained_weight_identity(run_manifest), reloaded.weight_identity
    )
    update_run_manifest(
        run_paths.run_manifest_path,
        {
            "hub_reload_status": hub_reload_status,
            "base_weights_restore_status": restore_status,
            "restored_weight_repo_id": reloaded.weight_identity.repo_id,
            "restored_weight_revision": reloaded.weight_identity.revision,
        },
    )
    record_pipeline_check(
        run_paths.run_manifest_path,
        "hub_reload_generation",
        hub_reload_status,
        {**cast(dict[str, JsonValue], reloaded.generation), "commit_sha": commit_sha},
    )
    record_pipeline_check(
        run_paths.run_manifest_path,
        "hub_reload_rag_json",
        judge_rag_json_status(reloaded.generation),
        {
            "commit_sha": commit_sha,
            "rag_json_error": reloaded.generation["rag_json_error"],
        },
    )
    return HubReloadResult(
        commit_sha=commit_sha,
        hub_reload_status=hub_reload_status,
        base_weights_restore_status=restore_status,
        restored_weight_identity=reloaded.weight_identity,
        generation=reloaded.generation,
        summary_line=describe_reload_outcome(hub_reload_status, restore_status),
    )


def verify_hub_reload(
    settings: SftRunSettings, run_paths: RunPaths, prepared: PreparedData
) -> HubReloadResult | HubSkipped:
    if not is_hub_target_configured(settings):
        return HubSkipped(reason=describe_hub_skip_reason(settings, "Hub 재로드"))
    run_manifest = read_run_manifest(run_paths.run_manifest_path)
    repo_id, commit_sha = _read_uploaded_commit(run_manifest)
    configure_hub_timeout(settings.hub_timeout_seconds)
    reloaded = _reload_with_failure_record(
        settings, run_paths, prepared, repo_id, commit_sha
    )
    release_gpu_memory()
    return _record_hub_reload(run_paths, run_manifest, commit_sha, reloaded)
