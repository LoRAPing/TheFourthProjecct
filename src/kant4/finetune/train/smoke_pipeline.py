import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Literal, cast

from transformers import PreTrainedTokenizerBase, TrainerCallback
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

from .batch_verification import (
    BatchComparison,
    CapturedBatch,
    compare_examples_with_batch,
)
from .chat_tokenization import (
    ChatTokenizer,
    ExcludedReason,
    TemplateAlignmentReport,
    build_training_example,
    resolve_end_of_turn_id,
    verify_template_alignment,
)
from .jsonl_source import (
    JsonObject,
    JsonValue,
    SourceRow,
    build_qa_record,
    compute_file_sha256,
    find_missing_required_fields,
    read_jsonl_rows,
)
from .manifests import (
    DATASET_MANIFEST_FILENAME,
    RUN_MANIFEST_FILENAME,
    CheckStatus,
    DatasetManifest,
    DatasetRowSummary,
    ExcludedRow,
    OverLimitRow,
    PipelineCheck,
    ResumeMismatchError,
    ResumeRejectionCheck,
    RunManifest,
    build_dataset_manifest,
    check_resume_rejects_changed_selection,
    format_utc_timestamp,
    read_run_manifest,
    update_run_manifest,
    validate_resume_inputs,
    write_json_atomically,
)
from .model_setup import (
    TrainingSession,
    WeightIdentity,
    judge_base_weights_restore,
    load_training_session,
    release_gpu_memory,
    release_training_session,
    require_session_model,
)
from .oom_search import (
    AttemptRecord,
    append_attempt_record,
    build_run_id,
    build_search_key,
    choose_next_profile,
    choose_next_search_profile,
    is_out_of_memory_error,
    read_attempt_records,
)
from .sample_selection import (
    PreparedRow,
    compute_training_examples_sha256,
    order_training_rows,
)
from .session_check import (
    FreeVramReport,
    PeakVramReading,
    SessionReport,
    read_peak_vram,
    reset_peak_vram_stats,
)
from .settings import (
    ActualConfig,
    ProfileChoice,
    SftRunSettings,
    TrainProfile,
    build_actual_config,
    build_indexed_profile_choice,
    build_profile_record,
)
from .sft_training import (
    CHECKPOINT_DIRNAME,
    REQUIRED_CHECKPOINT_FILES,
    SftTrainerParts,
    StopAfterCheckpointCallback,
    TrainingOutcome,
    TrainingProgressCallback,
    build_recording_collator,
    build_sft_trainer,
    find_latest_checkpoint,
    find_latest_complete_checkpoint,
    find_missing_checkpoint_files,
    run_trainer,
    summarize_exception,
)

ATTEMPT_LOG_FILENAME = "oom_attempts.json"
FINAL_ADAPTER_DIRNAME = "final_adapter"
HUB_DOWNLOAD_DIRNAME = "hub_download"
FRAMEWORK_NAME = "unsloth"
TRAINING_METHOD = "QLoRA SFT"
MIN_FREE_VRAM_RATIO_FOR_NEXT_PROFILE = 0.9
UNEXPECTED_FAILURE_STAGE = "unexpected_error"
ATTEMPT_PEAK_VRAM_BASIS = (
    "torch.cuda.max_memory_reserved since attempt start, model load included"
)
RESUME_PEAK_VRAM_BASIS_WITH_LOAD = (
    "torch.cuda.max_memory_reserved since resume start, model load included"
)
RESUME_PEAK_VRAM_BASIS_REUSED_MODEL = (
    "torch.cuda.max_memory_reserved since resume start, "
    "model reused from the same session"
)
RESTART_GUIDANCE = (
    "런타임을 다시 시작한 뒤 1~8번 셀을 다시 실행한다. "
    "oom_attempts.json 의 시도 기록을 읽어 다음 프로필부터 이어간다."
)

SearchStatus = Literal["passed", "oom", "failed", "restart_required", "exhausted"]


@dataclass(frozen=True)
class RunPaths:
    run_dir: Path
    dataset_manifest_path: Path
    run_manifest_path: Path
    checkpoint_dir: Path
    final_adapter_dir: Path
    hub_download_dir: Path


@dataclass(frozen=True)
class PreparedData:
    file_sha256: str
    ordered_rows: list[PreparedRow]
    selected_row_numbers: list[int]
    dataset_manifest: DatasetManifest
    template_alignment: TemplateAlignmentReport
    end_of_turn_id: int
    longest_example_length: int
    training_max_length: int


@dataclass(frozen=True)
class ProfileSearchResult:
    status: SearchStatus
    run_paths: RunPaths | None
    session: TrainingSession | None
    message: str
    prepared: PreparedData


@dataclass(frozen=True)
class ResumeResult:
    run_paths: RunPaths
    session: TrainingSession
    global_step: int
    reached_total_steps: bool


@dataclass(frozen=True)
class AttemptFailure:
    outcome: Literal["oom", "failed"]
    failure_stage: str
    error_summary: str | None


@dataclass(frozen=True)
class FirstStepsResult:
    outcome: TrainingOutcome
    captured_batch: CapturedBatch | None


@dataclass(frozen=True)
class TrainingRunContext:
    settings: SftRunSettings
    tokenizer: PreTrainedTokenizerBase
    prepared: PreparedData
    choice: ProfileChoice
    run_paths: RunPaths


def build_run_paths(run_dir: str | Path) -> RunPaths:
    run_root = Path(run_dir)
    return RunPaths(
        run_dir=run_root,
        dataset_manifest_path=run_root / DATASET_MANIFEST_FILENAME,
        run_manifest_path=run_root / RUN_MANIFEST_FILENAME,
        checkpoint_dir=run_root / CHECKPOINT_DIRNAME,
        final_adapter_dir=run_root / FINAL_ADAPTER_DIRNAME,
        hub_download_dir=run_root / HUB_DOWNLOAD_DIRNAME,
    )


def build_attempt_log_path(settings: SftRunSettings) -> Path:
    return Path(settings.output_root) / ATTEMPT_LOG_FILENAME


def build_custom_profile(
    profile_values: tuple[int, int, int, int] | None,
) -> TrainProfile | None:
    return None if profile_values is None else TrainProfile(*profile_values)


def convert_passed_to_check_status(passed: bool) -> CheckStatus:
    return "passed" if passed else "failed"


def record_pipeline_check(
    run_manifest_path: str | Path,
    check_name: str,
    status: CheckStatus,
    detail: JsonValue,
) -> RunManifest:
    pipeline_checks = dict(read_run_manifest(run_manifest_path)["pipeline_checks"])
    pipeline_checks[check_name] = PipelineCheck(status=status, detail=detail)
    return update_run_manifest(
        run_manifest_path, {"pipeline_checks": cast(JsonValue, pipeline_checks)}
    )


def _classify_source_row(
    source_row: SourceRow, tokenizer: ChatTokenizer, settings: SftRunSettings
) -> PreparedRow | ExcludedRow:
    if source_row.record is None:
        return ExcludedRow(
            row_number=source_row.row_number,
            record_id=None,
            reason=source_row.error or "parse_error",
        )
    missing_fields = find_missing_required_fields(source_row.record)
    if missing_fields:
        return ExcludedRow(
            row_number=source_row.row_number,
            record_id=None,
            reason=f"missing_fields: {missing_fields}",
        )
    qa_record = build_qa_record(source_row.record)
    example = build_training_example(tokenizer, qa_record, settings)
    if isinstance(example, ExcludedReason):
        return ExcludedRow(
            row_number=source_row.row_number,
            record_id=qa_record.record_id,
            reason=f"{example.code}: {example.detail}",
        )
    return PreparedRow(
        row_number=source_row.row_number, record=qa_record, example=example
    )


def split_source_rows(
    source_rows: Sequence[SourceRow], tokenizer: ChatTokenizer, settings: SftRunSettings
) -> tuple[list[PreparedRow], list[ExcludedRow]]:
    prepared_rows: list[PreparedRow] = []
    excluded_rows: list[ExcludedRow] = []
    for source_row in source_rows:
        classified_row = _classify_source_row(source_row, tokenizer, settings)
        if isinstance(classified_row, PreparedRow):
            prepared_rows.append(classified_row)
        else:
            # print(
            #     f"제외: {classified_row['row_number']}행 "
            #     f"id={classified_row['record_id']} "
            #     f"사유={classified_row['reason']}"
            # )
            excluded_rows.append(classified_row)
    return prepared_rows, excluded_rows


# def _warn_about_small_or_short_data(
#     settings: SftRunSettings, valid_count: int, longest_example_length: int
# ) -> None:
#     if valid_count < settings.min_valid_samples:
#         print(
#             f"경고: 유효 행 {valid_count}건 < 최소 {settings.min_valid_samples}건. "
#             "마이크로배치 8 확인이 되지 않는다."
#         )
#     if longest_example_length < settings.long_sample_min_tokens:
#         print(
#             f"경고: 가장 긴 샘플 {longest_example_length} 토큰 < 기준 "
#             f"{settings.long_sample_min_tokens} 토큰. 긴 배치 검증이 되지 않는다."
#         )


def _decide_over_limit_included(
    settings: SftRunSettings, file_sha256: str, over_limit_row_count: int
) -> bool:
    if over_limit_row_count == 0:
        return True
    included_search_key = build_search_key(settings, file_sha256, True)
    attempts = read_attempt_records(build_attempt_log_path(settings))
    return choose_next_search_profile(attempts, included_search_key) is not None


def _build_over_limit_row(prepared_row: PreparedRow) -> OverLimitRow:
    return OverLimitRow(
        row_number=prepared_row.row_number,
        record_id=prepared_row.record.record_id,
        token_count=len(prepared_row.example.input_ids),
    )


def _build_token_limit_excluded_row(
    prepared_row: PreparedRow, max_total_tokens: int
) -> ExcludedRow:
    return ExcludedRow(
        row_number=prepared_row.row_number,
        record_id=prepared_row.record.record_id,
        reason=(
            f"token_limit_after_oom: 합산 {len(prepared_row.example.input_ids)} 토큰 "
            f"> 상한 {max_total_tokens}"
        ),
    )


def _select_training_rows(
    settings: SftRunSettings,
    tokenizer: ChatTokenizer,
    source_rows: Sequence[SourceRow],
    file_sha256: str,
) -> tuple[list[PreparedRow], DatasetRowSummary]:
    prepared_rows, excluded_rows = split_source_rows(source_rows, tokenizer, settings)
    over_limit_rows = [
        prepared_row
        for prepared_row in prepared_rows
        if len(prepared_row.example.input_ids) > settings.max_total_tokens
    ]
    over_limit_included = _decide_over_limit_included(
        settings, file_sha256, len(over_limit_rows)
    )
    if not over_limit_included:
        prepared_rows = [
            prepared_row
            for prepared_row in prepared_rows
            if len(prepared_row.example.input_ids) <= settings.max_total_tokens
        ]
        excluded_rows = sorted(
            [
                *excluded_rows,
                *[
                    _build_token_limit_excluded_row(row, settings.max_total_tokens)
                    for row in over_limit_rows
                ],
            ],
            key=lambda excluded_row: excluded_row["row_number"],
        )
    return prepared_rows, DatasetRowSummary(
        total_samples=len(source_rows),
        valid_samples=len(prepared_rows),
        excluded_rows=excluded_rows,
        over_limit_rows=[_build_over_limit_row(row) for row in over_limit_rows],
        over_limit_included=over_limit_included,
    )


def prepare_training_data(
    settings: SftRunSettings, tokenizer: ChatTokenizer
) -> PreparedData:
    file_sha256 = compute_file_sha256(settings.dataset_path)
    source_rows = read_jsonl_rows(settings.dataset_path, settings.field_mapping)
    prepared_rows, row_summary = _select_training_rows(
        settings, tokenizer, source_rows, file_sha256
    )
    if not prepared_rows:
        raise ValueError(
            f"{settings.dataset_path} 에 유효한 학습 행이 없다. "
            "위에 출력한 제외 사유를 확인한다."
        )
    ordered_rows = order_training_rows(
        prepared_rows, settings.data_seed, settings.max_train_samples
    )
    template_alignment = verify_template_alignment(
        tokenizer, ordered_rows[0].record, ordered_rows[0].example, settings
    )
    if not template_alignment["passed"]:
        raise ValueError(f"학습·추론 템플릿 정렬 검사가 실패했다: {template_alignment}")
    longest_example_length = len(ordered_rows[0].example.input_ids)
    # _warn_about_small_or_short_data(
    #     settings, len(prepared_rows), longest_example_length
    # )
    return PreparedData(
        file_sha256=file_sha256,
        ordered_rows=ordered_rows,
        selected_row_numbers=[prepared_row.row_number for prepared_row in ordered_rows],
        dataset_manifest=build_dataset_manifest(
            settings,
            file_sha256,
            row_summary,
            datetime.now(UTC),
            compute_training_examples_sha256(ordered_rows),
        ),
        template_alignment=template_alignment,
        end_of_turn_id=resolve_end_of_turn_id(tokenizer, settings.end_of_turn_token),
        longest_example_length=longest_example_length,
        training_max_length=max(settings.max_total_tokens, longest_example_length),
    )


def build_data_checks(
    settings: SftRunSettings, prepared: PreparedData
) -> dict[str, PipelineCheck]:
    valid_samples = prepared.dataset_manifest["valid_samples"]
    return {
        "template_alignment": PipelineCheck(
            status=convert_passed_to_check_status(
                prepared.template_alignment["passed"]
            ),
            detail=cast(JsonValue, prepared.template_alignment),
        ),
        "valid_sample_count": PipelineCheck(
            status=convert_passed_to_check_status(
                valid_samples >= settings.min_valid_samples
            ),
            detail={
                "valid_samples": valid_samples,
                "train_samples": len(prepared.ordered_rows),
                "min_valid_samples": settings.min_valid_samples,
            },
        ),
        "long_sample_in_first_batch": PipelineCheck(
            status=convert_passed_to_check_status(
                prepared.longest_example_length >= settings.long_sample_min_tokens
            ),
            detail={
                "row_number": prepared.ordered_rows[0].row_number,
                "token_count": prepared.longest_example_length,
                "min_tokens": settings.long_sample_min_tokens,
                "max_total_tokens": settings.max_total_tokens,
            },
        ),
    }


def build_initial_run_manifest(
    settings: SftRunSettings,
    prepared: PreparedData,
    choice: ProfileChoice,
    run_paths: RunPaths,
    environment: SessionReport,
) -> RunManifest:
    return RunManifest(
        experiment_id=run_paths.run_dir.name,
        dataset_manifest=str(run_paths.dataset_manifest_path),
        train_samples=len(prepared.ordered_rows),
        selected_row_numbers=prepared.selected_row_numbers,
        model_id=settings.model_id,
        model_revision=settings.model_revision,
        weight_repo_id=None,
        weight_revision=None,
        framework=FRAMEWORK_NAME,
        training_method=TRAINING_METHOD,
        quantization={},
        requested_config=build_actual_config(
            settings,
            build_indexed_profile_choice(0, None),
            prepared.training_max_length,
        ),
        actual_config=build_actual_config(
            settings, choice, prepared.training_max_length
        ),
        environment=cast(JsonObject, environment),
        training_steps=None,
        peak_vram_gib=None,
        peak_vram_basis=None,
        training_time_seconds=None,
        final_loss=None,
        checkpoint_path=None,
        status="pending",
        failure_stage=None,
        huggingface_repo_id=settings.hub_repo_id or None,
        huggingface_branch=settings.hub_branch or None,
        huggingface_commit_sha=None,
        upload_status="not_run",
        hub_reload_status="not_run",
        base_weights_restore_status="not_run",
        restored_weight_repo_id=None,
        restored_weight_revision=None,
        pipeline_checks=build_data_checks(settings, prepared),
        updated_at=format_utc_timestamp(datetime.now(UTC)),
    )


def start_run(
    settings: SftRunSettings,
    prepared: PreparedData,
    choice: ProfileChoice,
    environment: SessionReport,
) -> RunPaths:
    Path(settings.output_root).mkdir(parents=True, exist_ok=True)
    run_id = build_run_id(
        settings.run_name_prefix, settings.dataset_type, choice.label, datetime.now(UTC)
    )
    run_paths = build_run_paths(Path(settings.output_root) / run_id)
    run_paths.run_dir.mkdir(exist_ok=False)
    write_json_atomically(run_paths.dataset_manifest_path, prepared.dataset_manifest)
    write_json_atomically(
        run_paths.run_manifest_path,
        build_initial_run_manifest(settings, prepared, choice, run_paths, environment),
    )
    # print(
    #     f"새 실행: {run_paths.run_dir} "
    #     f"({choice.label}: {choice.profile}, 사유: {choice.reason})"
    # )
    return run_paths


def _append_profile_attempt(
    run_context: TrainingRunContext,
    failure: AttemptFailure | None,
    peak_vram: PeakVramReading,
    first_step_passed: bool,
) -> None:
    settings = run_context.settings
    choice = run_context.choice
    append_attempt_record(
        build_attempt_log_path(settings),
        AttemptRecord(
            run_id=run_context.run_paths.run_dir.name,
            search_key=build_search_key(
                settings,
                run_context.prepared.file_sha256,
                run_context.prepared.dataset_manifest["over_limit_included"],
            ),
            profile_index=choice.profile_index,
            profile=build_profile_record(choice.profile),
            label=choice.label,
            reason=choice.reason,
            outcome="passed" if failure is None else failure.outcome,
            failure_stage=None if failure is None else failure.failure_stage,
            peak_vram_gib=peak_vram["peak_reserved_gib"],
            peak_vram_basis=peak_vram["basis"],
            first_step_passed=first_step_passed,
            recorded_at=format_utc_timestamp(datetime.now(UTC)),
        ),
    )


def _build_outcome_changes(outcome: TrainingOutcome | None) -> dict[str, JsonValue]:
    if outcome is None:
        return {}
    return {
        "training_steps": outcome["global_step"],
        "final_loss": outcome["final_loss"],
        "training_time_seconds": outcome["training_time_seconds"],
    }


def load_attempt_session(
    settings: SftRunSettings,
    profile: TrainProfile,
    tokenizer: PreTrainedTokenizerBase,
    training_max_length: int,
) -> TrainingSession | AttemptFailure:
    try:
        loaded_session = load_training_session(
            settings, profile, tokenizer, training_max_length
        )
    except RuntimeError as error:
        if not is_out_of_memory_error(error):
            raise
        oom_summary = summarize_exception(error)
    else:
        return loaded_session
    return AttemptFailure(
        outcome="oom", failure_stage="model_load", error_summary=oom_summary
    )


def record_loaded_model(run_paths: RunPaths, session: TrainingSession) -> None:
    quantization_report = session.quantization_report
    update_run_manifest(
        run_paths.run_manifest_path,
        {
            "weight_repo_id": session.weight_identity.repo_id,
            "weight_revision": session.weight_identity.revision,
            "quantization": cast(JsonValue, quantization_report),
        },
    )
    record_pipeline_check(
        run_paths.run_manifest_path,
        "base_weights_4bit_frozen",
        convert_passed_to_check_status(
            quantization_report["load_in_4bit"]
            and quantization_report["linear_4bit_module_count"] > 0
            and session.trainable_report["only_lora_trainable"]
        ),
        cast(JsonValue, {**quantization_report, **session.trainable_report}),
    )


def compute_first_segment_target_step(settings: SftRunSettings) -> int:
    if settings.stop_after_checkpoint_step is None:
        return settings.total_steps
    return min(settings.stop_after_checkpoint_step, settings.total_steps)


def _train_first_steps(
    run_context: TrainingRunContext, session: TrainingSession
) -> FirstStepsResult:
    settings = run_context.settings
    run_paths = run_context.run_paths
    collator = build_recording_collator(run_context.tokenizer)
    callbacks: list[TrainerCallback] = [
        TrainingProgressCallback(run_paths.run_manifest_path)
    ]
    if settings.stop_after_checkpoint_step is not None:
        callbacks.append(
            StopAfterCheckpointCallback(settings.stop_after_checkpoint_step)
        )
    build_trainer = partial(
        build_sft_trainer,
        SftTrainerParts(
            model=require_session_model(session),
            tokenizer=run_context.tokenizer,
            ordered_rows=run_context.prepared.ordered_rows,
            collator=collator,
            callbacks=callbacks,
            training_max_length=run_context.prepared.training_max_length,
        ),
        settings,
        run_context.choice.profile,
        run_paths.checkpoint_dir,
    )
    update_run_manifest(run_paths.run_manifest_path, {"status": "running"})
    outcome = run_trainer(
        build_trainer, None, compute_first_segment_target_step(settings)
    )
    return FirstStepsResult(outcome=outcome, captured_batch=collator.captured_batch)


def _build_batch_rows_detail(
    prepared: PreparedData, comparisons: Sequence[BatchComparison]
) -> dict[str, JsonValue]:
    return {
        "failed_row_positions": [
            comparison["row_position"]
            for comparison in comparisons
            if not comparison["passed"]
        ],
        "rows": cast(
            JsonValue,
            [
                {
                    **comparison,
                    "row_number": prepared.ordered_rows[
                        comparison["row_position"]
                    ].row_number,
                }
                for comparison in comparisons
            ],
        ),
    }


def _record_batch_check(
    run_paths: RunPaths,
    prepared: PreparedData,
    profile: TrainProfile,
    captured_batch: CapturedBatch | None,
) -> None:
    if captured_batch is None:
        record_pipeline_check(
            run_paths.run_manifest_path,
            "trainer_batch_preserved",
            "failed",
            "Trainer 가 RecordingSeq2SeqCollator 를 부르지 않았다. "
            "collator 가 바뀌었는지 확인한다.",
        )
        return
    comparisons = compare_examples_with_batch(
        [prepared_row.example for prepared_row in prepared.ordered_rows],
        captured_batch,
        prepared.end_of_turn_id,
        prepared.training_max_length,
    )
    batch_rows = len(captured_batch["input_ids"])
    record_pipeline_check(
        run_paths.run_manifest_path,
        "trainer_batch_preserved",
        convert_passed_to_check_status(
            all(comparison["passed"] for comparison in comparisons)
            and len(comparisons) == batch_rows == profile.micro_batch_size
        ),
        {
            "batch_rows": batch_rows,
            "micro_batch_size": profile.micro_batch_size,
            **_build_batch_rows_detail(prepared, comparisons),
        },
    )


def _record_checkpoint_check(
    run_paths: RunPaths, check_name: str, expected_step: int
) -> None:
    latest_checkpoint = find_latest_checkpoint(run_paths.checkpoint_dir)
    missing_files = (
        find_missing_checkpoint_files(latest_checkpoint)
        if latest_checkpoint
        else list(REQUIRED_CHECKPOINT_FILES)
    )
    expected_name = f"{PREFIX_CHECKPOINT_DIR}-{expected_step}"
    record_pipeline_check(
        run_paths.run_manifest_path,
        check_name,
        convert_passed_to_check_status(
            latest_checkpoint is not None
            and Path(latest_checkpoint).name == expected_name
            and not missing_files
        ),
        {
            "latest_checkpoint": latest_checkpoint,
            "expected_checkpoint": expected_name,
            "missing_files": cast(JsonValue, missing_files),
        },
    )


def _finish_failed_attempt(
    run_context: TrainingRunContext,
    failure: AttemptFailure,
    peak_vram: PeakVramReading,
    outcome: TrainingOutcome | None,
) -> ProfileSearchResult:
    run_paths = run_context.run_paths
    update_run_manifest(
        run_paths.run_manifest_path,
        {
            "status": "failed",
            "failure_stage": failure.failure_stage,
            "peak_vram_gib": peak_vram["peak_reserved_gib"],
            "peak_vram_basis": peak_vram["basis"],
            **_build_outcome_changes(outcome),
        },
    )
    record_pipeline_check(
        run_paths.run_manifest_path,
        "first_optimizer_step",
        "failed",
        {
            "failure_stage": failure.failure_stage,
            "error_summary": failure.error_summary,
            "global_step": None if outcome is None else outcome["global_step"],
        },
    )
    message = (
        f"[{run_context.choice.label}] {failure.outcome} ({failure.failure_stage}) "
        f"{failure.error_summary} "
        f"/ peak reserved {peak_vram['peak_reserved_gib']} GiB ({peak_vram['basis']})"
    )
    # print(message)
    return ProfileSearchResult(
        status=failure.outcome,
        run_paths=run_paths,
        session=None,
        message=message,
        prepared=run_context.prepared,
    )


def _finish_passed_attempt(
    run_context: TrainingRunContext,
    first_steps: FirstStepsResult,
    peak_vram: PeakVramReading,
) -> str:
    settings = run_context.settings
    choice = run_context.choice
    run_paths = run_context.run_paths
    outcome = first_steps.outcome
    reached_total_steps = outcome["global_step"] >= settings.total_steps
    update_run_manifest(
        run_paths.run_manifest_path,
        {
            "status": "completed" if reached_total_steps else "interrupted",
            "failure_stage": None,
            "peak_vram_gib": peak_vram["peak_reserved_gib"],
            "peak_vram_basis": peak_vram["basis"],
            **_build_outcome_changes(outcome),
        },
    )
    record_pipeline_check(
        run_paths.run_manifest_path,
        "first_optimizer_step",
        "passed",
        cast(JsonValue, {**outcome, "profile": build_profile_record(choice.profile)}),
    )
    _record_batch_check(
        run_paths,
        run_context.prepared,
        choice.profile,
        first_steps.captured_batch,
    )
    _record_checkpoint_check(run_paths, "checkpoint_saved", outcome["global_step"])
    message = (
        f"[{choice.label}] 통과: global_step {outcome['global_step']}, "
        f"loss {outcome['final_loss']}"
        f" / peak reserved {peak_vram['peak_reserved_gib']} GiB ({peak_vram['basis']})"
    )
    # print(message)
    return message


def _execute_profile_attempt(run_context: TrainingRunContext) -> ProfileSearchResult:
    choice = run_context.choice
    run_paths = run_context.run_paths
    reset_peak_vram_stats()
    loaded_session = load_attempt_session(
        run_context.settings,
        choice.profile,
        run_context.tokenizer,
        run_context.prepared.training_max_length,
    )
    if isinstance(loaded_session, AttemptFailure):
        peak_vram = read_peak_vram(ATTEMPT_PEAK_VRAM_BASIS)
        _append_profile_attempt(run_context, loaded_session, peak_vram, False)
        return _finish_failed_attempt(run_context, loaded_session, peak_vram, None)
    record_loaded_model(run_paths, loaded_session)
    first_steps = _train_first_steps(run_context, loaded_session)
    peak_vram = read_peak_vram(ATTEMPT_PEAK_VRAM_BASIS)
    outcome = first_steps.outcome
    if outcome["outcome"] != "passed":
        failure = AttemptFailure(
            outcome="oom" if outcome["outcome"] == "oom" else "failed",
            failure_stage=(
                "training"
                if outcome["outcome"] == "oom" or outcome["first_step_passed"]
                else "first_step"
            ),
            error_summary=outcome["error_summary"],
        )
        _append_profile_attempt(
            run_context, failure, peak_vram, outcome["first_step_passed"]
        )
        return _finish_failed_attempt(run_context, failure, peak_vram, outcome)
    _append_profile_attempt(run_context, None, peak_vram, True)
    message = _finish_passed_attempt(run_context, first_steps, peak_vram)
    return ProfileSearchResult(
        status="passed",
        run_paths=run_paths,
        session=loaded_session,
        message=message,
        prepared=run_context.prepared,
    )


def run_profile_attempt(
    settings: SftRunSettings,
    tokenizer: PreTrainedTokenizerBase,
    prepared: PreparedData,
    environment: SessionReport,
    choice: ProfileChoice,
) -> ProfileSearchResult:
    run_paths = start_run(settings, prepared, choice, environment)
    try:
        return _execute_profile_attempt(
            TrainingRunContext(
                settings=settings,
                tokenizer=tokenizer,
                prepared=prepared,
                choice=choice,
                run_paths=run_paths,
            )
        )
    except Exception:
        update_run_manifest(
            run_paths.run_manifest_path,
            {"status": "failed", "failure_stage": UNEXPECTED_FAILURE_STAGE},
        )
        raise


def has_enough_free_vram(free_vram: FreeVramReport) -> bool:
    free_vram_gib = free_vram["free_vram_gib"]
    total_vram_gib = free_vram["total_vram_gib"]
    if free_vram_gib is None or not total_vram_gib:
        return True
    return free_vram_gib / total_vram_gib >= MIN_FREE_VRAM_RATIO_FOR_NEXT_PROFILE


def _has_included_over_limit_rows(prepared: PreparedData) -> bool:
    dataset_manifest = prepared.dataset_manifest
    return dataset_manifest["over_limit_included"] and bool(
        dataset_manifest["over_limit_rows"]
    )


def run_profile_search(
    settings: SftRunSettings,
    tokenizer: PreTrainedTokenizerBase,
    prepared: PreparedData,
    environment: SessionReport,
) -> ProfileSearchResult:
    search_result = _search_profiles(settings, tokenizer, prepared, environment)
    if search_result.status != "exhausted" or not _has_included_over_limit_rows(
        prepared
    ):
        return search_result
    excluded_prepared = prepare_training_data(settings, tokenizer)
    retried_result = _search_profiles(
        settings, tokenizer, excluded_prepared, environment
    )
    over_limit_row_count = len(prepared.dataset_manifest["over_limit_rows"])
    return dataclasses.replace(
        retried_result,
        message=(
            f"상한 초과 {over_limit_row_count}행을 포함한 탐색이 모든 프로필에서 "
            "OOM 이라 그 행을 빼고 0번 프로필부터 다시 탐색했다.\n"
            f"{retried_result.message}"
        ),
    )


def _search_profiles(
    settings: SftRunSettings,
    tokenizer: PreTrainedTokenizerBase,
    prepared: PreparedData,
    environment: SessionReport,
) -> ProfileSearchResult:
    attempt_log_path = build_attempt_log_path(settings)
    search_key = build_search_key(
        settings, prepared.file_sha256, prepared.dataset_manifest["over_limit_included"]
    )
    while (
        choice := choose_next_profile(
            settings, read_attempt_records(attempt_log_path), search_key
        )
    ) is not None:
        attempt_result = run_profile_attempt(
            settings, tokenizer, prepared, environment, choice
        )
        if attempt_result.status != "oom":
            return attempt_result
        free_vram = release_gpu_memory()
        if not has_enough_free_vram(free_vram):
            return dataclasses.replace(
                attempt_result,
                status="restart_required",
                message=f"{attempt_result.message}\n"
                f"정리 후 가용 VRAM {free_vram['free_vram_gib']}"
                f" / {free_vram['total_vram_gib']} GiB 가 90% 미만이다. "
                f"{RESTART_GUIDANCE}",
            )
        if settings.custom_profile is not None or settings.profile_index is not None:
            return attempt_result
    return ProfileSearchResult(
        status="exhausted",
        run_paths=None,
        session=None,
        message=(
            "OOM 하향 프로필을 모두 시도했다. "
            "oom_attempts.json 과 각 run_manifest 를 확인한다."
        ),
        prepared=prepared,
    )


def _resolve_resume_target(
    settings: SftRunSettings, search_result: ProfileSearchResult | None
) -> tuple[RunPaths, TrainingSession | None]:
    if settings.resume_run_dir:
        return build_run_paths(settings.resume_run_dir), None
    if (
        search_result is None
        or search_result.status != "passed"
        or search_result.run_paths is None
    ):
        raise ValueError(
            "재개할 실행이 없다. 8번 셀(프로필 탐색)이 통과했는지 확인하거나 "
            "settings.resume_run_dir 에 실행 폴더를 적는다."
        )
    return search_result.run_paths, search_result.session


def _find_resumable_checkpoint(run_paths: RunPaths) -> tuple[str, list[str]]:
    selection = find_latest_complete_checkpoint(run_paths.checkpoint_dir)
    if selection.checkpoint_path is None:
        raise FileNotFoundError(
            f"{run_paths.checkpoint_dir} 에 재개용 파일이 모두 있는 체크포인트가 없다. "
            f"파일이 빠진 체크포인트: {selection.skipped_incomplete_checkpoints}"
        )
    return selection.checkpoint_path, selection.skipped_incomplete_checkpoints


def rebuild_profile_choice(actual_config: ActualConfig) -> ProfileChoice:
    return ProfileChoice(
        profile_index=actual_config["profile_index"],
        profile=TrainProfile(
            micro_batch_size=actual_config["micro_batch_size"],
            gradient_accumulation_steps=actual_config["gradient_accumulation_steps"],
            lora_rank=actual_config["lora_rank"],
            lora_alpha=actual_config["lora_alpha"],
        ),
        label=actual_config["profile_label"],
        reason=actual_config["profile_choice_reason"],
    )


def _continue_training(
    run_context: TrainingRunContext, session: TrainingSession, checkpoint_path: str
) -> TrainingOutcome:
    run_paths = run_context.run_paths
    build_trainer = partial(
        build_sft_trainer,
        SftTrainerParts(
            model=require_session_model(session),
            tokenizer=run_context.tokenizer,
            ordered_rows=run_context.prepared.ordered_rows,
            collator=build_recording_collator(run_context.tokenizer),
            callbacks=[TrainingProgressCallback(run_paths.run_manifest_path)],
            training_max_length=run_context.prepared.training_max_length,
        ),
        run_context.settings,
        run_context.choice.profile,
        run_paths.checkpoint_dir,
    )
    update_run_manifest(
        run_paths.run_manifest_path, {"status": "running", "failure_stage": None}
    )
    try:
        return run_trainer(
            build_trainer, checkpoint_path, run_context.settings.total_steps
        )
    except Exception:
        update_run_manifest(
            run_paths.run_manifest_path, {"status": "failed", "failure_stage": "resume"}
        )
        raise


def _finish_resume(
    run_context: TrainingRunContext,
    recorded_manifest: RunManifest,
    session: TrainingSession,
    outcome: TrainingOutcome,
    resume_detail: dict[str, JsonValue],
) -> bool:
    settings = run_context.settings
    run_paths = run_context.run_paths
    reached_total_steps = (
        outcome["outcome"] == "passed"
        and outcome["global_step"] == settings.total_steps
    )
    previous_seconds = recorded_manifest["training_time_seconds"] or 0.0
    update_run_manifest(
        run_paths.run_manifest_path,
        {
            "status": "completed" if reached_total_steps else "failed",
            "failure_stage": None if reached_total_steps else "resume",
            "training_steps": outcome["global_step"],
            "final_loss": outcome["final_loss"],
            "training_time_seconds": round(
                previous_seconds + outcome["training_time_seconds"], 3
            ),
        },
    )
    recorded_identity = WeightIdentity(
        recorded_manifest["weight_repo_id"], recorded_manifest["weight_revision"]
    )
    record_pipeline_check(
        run_paths.run_manifest_path,
        "resume_global_step",
        convert_passed_to_check_status(reached_total_steps),
        {
            **resume_detail,
            **cast(dict[str, JsonValue], outcome),
            "total_steps": settings.total_steps,
            "base_weights_match": judge_base_weights_restore(
                recorded_identity, session.weight_identity
            ),
        },
    )
    _record_checkpoint_check(
        run_paths, "final_checkpoint_saved", outcome["global_step"]
    )
    # print(
    #     f"재개 결과: global_step {outcome['global_step']} "
    #     f"/ 목표 {settings.total_steps}"
    # )
    return reached_total_steps


def _load_matching_resume_session(
    run_context: TrainingRunContext,
    recorded_manifest: RunManifest,
    session: TrainingSession | None,
) -> TrainingSession:
    if session is None:
        session = load_training_session(
            run_context.settings,
            run_context.choice.profile,
            run_context.tokenizer,
            run_context.prepared.training_max_length,
        )
    recorded_identity = WeightIdentity(
        recorded_manifest["weight_repo_id"], recorded_manifest["weight_revision"]
    )
    if (
        judge_base_weights_restore(recorded_identity, session.weight_identity)
        == "mismatch"
    ):
        release_training_session(session)
        raise ResumeMismatchError(
            f"재개를 중단한다. {run_context.run_paths.run_dir} 의 기반 가중치 "
            f"{recorded_identity} 와 지금 불러온 가중치 {session.weight_identity} "
            "가 다르다. settings.model_id·model_revision 을 기록과 맞춘다."
        )
    return session


def resume_run(
    settings: SftRunSettings,
    tokenizer: PreTrainedTokenizerBase,
    prepared: PreparedData,
    environment: SessionReport,
    search_result: ProfileSearchResult | None,
) -> ResumeResult:
    run_paths, session = _resolve_resume_target(settings, search_result)
    checkpoint_path, skipped_checkpoints = _find_resumable_checkpoint(run_paths)
    recorded_manifest = read_run_manifest(run_paths.run_manifest_path)
    choice = rebuild_profile_choice(recorded_manifest["actual_config"])
    validate_resume_inputs(
        run_paths.run_dir,
        prepared.dataset_manifest,
        prepared.selected_row_numbers,
        build_actual_config(settings, choice, prepared.training_max_length),
    )
    reset_peak_vram_stats()
    peak_basis = (
        RESUME_PEAK_VRAM_BASIS_WITH_LOAD
        if session is None
        else RESUME_PEAK_VRAM_BASIS_REUSED_MODEL
    )
    run_context = TrainingRunContext(
        settings=settings,
        tokenizer=tokenizer,
        prepared=prepared,
        choice=choice,
        run_paths=run_paths,
    )
    session = _load_matching_resume_session(run_context, recorded_manifest, session)
    outcome = _continue_training(run_context, session, checkpoint_path)
    resume_detail: dict[str, JsonValue] = {
        "resumed_from": checkpoint_path,
        "skipped_incomplete_checkpoints": cast(JsonValue, skipped_checkpoints),
        "peak_vram": cast(JsonValue, read_peak_vram(peak_basis)),
        "session_checked_at": environment["checked_at"],
        "gpu_name": environment["gpu_name"],
    }
    reached_total_steps = _finish_resume(
        run_context, recorded_manifest, session, outcome, resume_detail
    )
    return ResumeResult(
        run_paths=run_paths,
        session=session,
        global_step=outcome["global_step"],
        reached_total_steps=reached_total_steps,
    )


def verify_resume_rejection(
    prepared: PreparedData, run_paths: RunPaths
) -> ResumeRejectionCheck:
    recorded_manifest = read_run_manifest(run_paths.run_manifest_path)
    rejection_check = check_resume_rejects_changed_selection(
        run_paths.run_dir,
        prepared.dataset_manifest,
        prepared.selected_row_numbers,
        recorded_manifest["actual_config"],
    )
    record_pipeline_check(
        run_paths.run_manifest_path,
        "resume_rejects_changed_selection",
        convert_passed_to_check_status(rejection_check["passed"]),
        cast(JsonValue, rejection_check),
    )
    return rejection_check
