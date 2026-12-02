from dataclasses import dataclass
from typing import cast

from huggingface_hub import HfApi
from transformers import PreTrainedTokenizerBase

from .answer_generation import (
    GenerationResult,
    ReloadedGeneration,
    choose_generation_row,
    generate_with_saved_adapter,
)
from .errors import IncompleteRunExportError
from .hub_publishing import (
    configure_hub_timeout,
    download_model_snapshot,
    find_missing_final_model_files,
    read_hub_token,
    redact_secret,
    upload_final_model,
    verify_private_repo_branch,
)
from .jsonl_source import JsonValue
from .manifests import (
    CheckStatus,
    RestoreStatus,
    RunManifest,
    read_dataset_manifest,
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
from .oom_search import AttemptRecord, build_search_key, read_attempt_records
from .settings import ActualConfig, SftRunSettings
from .sft_training import summarize_exception
from .smoke_pipeline import (
    PreparedData,
    RunPaths,
    build_attempt_log_path,
    convert_passed_to_check_status,
    record_pipeline_check,
)

HUB_SETTINGS_REQUIRED_MESSAGE = (
    "설정 필요: settings.hub_repo_id 와 settings.hub_branch 를 채운 뒤 "
    "이 셀을 실행한다."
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


@dataclass(frozen=True)
class HubReloadResult:
    commit_sha: str
    hub_reload_status: CheckStatus
    base_weights_restore_status: RestoreStatus
    restored_weight_identity: WeightIdentity
    generation: GenerationResult
    summary_line: str


def is_hub_target_configured(settings: SftRunSettings) -> bool:
    return bool(
        settings.hub_repo_id
        and settings.hub_repo_id.strip()
        and settings.hub_branch
        and settings.hub_branch.strip()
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
    # print(f"최종 어댑터·토크나이저 저장: {run_paths.final_adapter_dir}")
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
    # print(
    #     f"로컬 재로드 답변 ({generation_row.row_number}행): "
    #     f"{reloaded.generation['answer_text']}"
    # )
    return reloaded.generation


def _upload_with_failure_record(
    settings: SftRunSettings, run_paths: RunPaths, hub_token: str
) -> str:
    repo_id = str(settings.hub_repo_id)
    branch = str(settings.hub_branch)
    upload_stage = "verify_target"
    try:
        hub_api = HfApi(token=hub_token)
        target_report = verify_private_repo_branch(hub_api, repo_id, branch)
        upload_stage = "upload"
        commit_sha = upload_final_model(
            hub_api,
            repo_id,
            branch,
            run_paths.final_adapter_dir,
            f"{run_paths.run_dir.name} 최종 어댑터·토크나이저",
        )
    except Exception as error:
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
        raise
    record_pipeline_check(
        run_paths.run_manifest_path,
        "hub_upload",
        "passed",
        {"branch_created": target_report.branch_created, "commit_sha": commit_sha},
    )
    return commit_sha


def publish_to_hub(settings: SftRunSettings, run_paths: RunPaths) -> str | None:
    if not is_hub_target_configured(settings):
        # print(HUB_SETTINGS_REQUIRED_MESSAGE)
        return None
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
    commit_sha = _upload_with_failure_record(settings, run_paths, hub_token)
    update_run_manifest(
        run_paths.run_manifest_path,
        {"huggingface_commit_sha": commit_sha, "upload_status": "passed"},
    )
    # print(
    #     f"Hub 업로드 완료: {settings.hub_repo_id}@{settings.hub_branch} "
    #     f"커밋 {commit_sha}"
    # )
    return commit_sha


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
    summary_line = describe_reload_outcome(hub_reload_status, restore_status)
    # print(f"Hub 커밋 {commit_sha} 재로드: {summary_line}")
    # print(f"답변: {reloaded.generation['answer_text']}")
    return HubReloadResult(
        commit_sha=commit_sha,
        hub_reload_status=hub_reload_status,
        base_weights_restore_status=restore_status,
        restored_weight_identity=reloaded.weight_identity,
        generation=reloaded.generation,
        summary_line=summary_line,
    )


def verify_hub_reload(
    settings: SftRunSettings, run_paths: RunPaths, prepared: PreparedData
) -> HubReloadResult | None:
    if not is_hub_target_configured(settings):
        # print(HUB_SETTINGS_REQUIRED_MESSAGE)
        return None
    run_manifest = read_run_manifest(run_paths.run_manifest_path)
    repo_id, commit_sha = _read_uploaded_commit(run_manifest)
    configure_hub_timeout(settings.hub_timeout_seconds)
    reloaded = _reload_with_failure_record(
        settings, run_paths, prepared, repo_id, commit_sha
    )
    release_gpu_memory()
    return _record_hub_reload(run_paths, run_manifest, commit_sha, reloaded)


def format_profile_config(config: ActualConfig) -> str:
    return (
        f"{config['profile_label']}: 마이크로배치 {config['micro_batch_size']} "
        f"\N{MULTIPLICATION SIGN} 누적 {config['gradient_accumulation_steps']} "
        f"(유효 {config['target_effective_batch_size']}), "
        f"rank {config['lora_rank']}, alpha {config['lora_alpha']}, "
        f"토큰 상한 {config['max_total_tokens']}, "
        f"학습 최대 길이 {config['training_max_length']}, {config['quantization']}"
    )


def format_attempt_record(attempt: AttemptRecord) -> str:
    profile = attempt["profile"]
    return (
        f"  {attempt['run_id']} {attempt['label']} "
        f"({profile['micro_batch_size']}, {profile['gradient_accumulation_steps']}, "
        f"{profile['lora_rank']}, {profile['lora_alpha']}) → {attempt['outcome']}"
        f" stage={attempt['failure_stage']} peak={attempt['peak_vram_gib']} GiB"
        f" first_step={attempt['first_step_passed']}"
    )


def _summarize_training_lines(
    settings: SftRunSettings, run_manifest: RunManifest
) -> list[str]:
    dataset_manifest = read_dataset_manifest(run_manifest["dataset_manifest"])
    search_key = build_search_key(
        settings,
        dataset_manifest["file_sha256"],
        dataset_manifest["over_limit_included"],
    )
    attempts = [
        attempt
        for attempt in read_attempt_records(build_attempt_log_path(settings))
        if attempt["search_key"] == search_key
    ]
    first_step_check = run_manifest["pipeline_checks"].get("first_optimizer_step")
    trained_on_l4 = run_manifest["environment"].get("is_l4") is True and (
        first_step_check is not None and first_step_check["status"] == "passed"
    )
    return [
        f"최초 설정: {format_profile_config(run_manifest['requested_config'])}",
        "OOM 탐색 이력:",
        *[format_attempt_record(attempt) for attempt in attempts],
        (
            f"실제 통과 설정: {format_profile_config(run_manifest['actual_config'])}"
            f" (사유: {run_manifest['actual_config']['profile_choice_reason']})"
        ),
        (
            f"데이터: {dataset_manifest['dataset_type']}"
            f" 전체 {dataset_manifest['total_samples']}"
            f" / 유효 {dataset_manifest['valid_samples']}"
            f" / 제외 {dataset_manifest['excluded_samples']}"
            f", 상한 초과 {len(dataset_manifest['over_limit_rows'])}건"
            f" {'포함' if dataset_manifest['over_limit_included'] else '제외'}"
            f", 학습 {run_manifest['train_samples']}건"
            f", sha256 {dataset_manifest['file_sha256']}"
        ),
        (
            f"학습: status={run_manifest['status']}"
            f" step={run_manifest['training_steps']}"
            f" loss={run_manifest['final_loss']}"
            f" peak={run_manifest['peak_vram_gib']} GiB"
            f" ({run_manifest['peak_vram_basis']})"
        ),
        (
            f"실제 L4 학습: {'수행' if trained_on_l4 else '미수행'}"
            f" (GPU {run_manifest['environment'].get('gpu_name')})"
        ),
    ]


def _summarize_hub_lines(run_manifest: RunManifest) -> list[str]:
    upload_status = run_manifest["upload_status"]
    return [
        (
            f"Hub 검증: {'수행' if upload_status != 'not_run' else '미수행'}"
            f" / {run_manifest['huggingface_repo_id']}"
            f"@{run_manifest['huggingface_branch']}"
            f" 커밋 {run_manifest['huggingface_commit_sha']} 업로드 {upload_status}"
        ),
        describe_reload_outcome(
            run_manifest["hub_reload_status"],
            run_manifest["base_weights_restore_status"],
        ),
        (
            f"재로드 가중치: {run_manifest['restored_weight_repo_id']}"
            f"@{run_manifest['restored_weight_revision']}"
            f" / 학습 가중치: {run_manifest['weight_repo_id']}"
            f"@{run_manifest['weight_revision']}"
        ),
    ]


def summarize_run(settings: SftRunSettings, run_paths: RunPaths) -> str:
    run_manifest = read_run_manifest(run_paths.run_manifest_path)
    check_lines = [
        f"  {check_name}: {pipeline_check['status']}"
        for check_name, pipeline_check in run_manifest["pipeline_checks"].items()
    ]
    return "\n".join(
        [
            f"실행 폴더: {run_paths.run_dir}",
            (
                f"매니페스트: {run_paths.dataset_manifest_path}, "
                f"{run_paths.run_manifest_path}"
            ),
            f"체크포인트: {run_manifest['checkpoint_path']}",
            f"최종 어댑터: {run_paths.final_adapter_dir}",
            *_summarize_training_lines(settings, run_manifest),
            "검증 항목:",
            *check_lines,
            *_summarize_hub_lines(run_manifest),
        ]
    )
