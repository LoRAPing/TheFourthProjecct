import dataclasses
from collections import Counter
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
    PreparedRow,
    TemplateAlignmentReport,
    build_training_example,
    compute_training_examples_sha256,
    order_training_rows,
    resolve_end_of_turn_id,
    verify_template_alignment,
)
from .context_headers import count_context_header_origins
from .conversation_turns import count_conversation_turns
from .index_chunks import (
    IndexChunkCatalog,
    IndexChunksReadError,
    load_index_chunk_catalog,
    read_index_file_sha256,
)
from .jsonl_source import (
    JsonObject,
    JsonValue,
    QaRecord,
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
    DatasetDigests,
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
    AttemptOutcome,
    build_run_dir,
    build_run_id,
    is_out_of_memory_error,
)
from .row_exclusions import ExcludedReason
from .session_check import (
    FreeVramReport,
    PeakVramReading,
    SessionReport,
    read_peak_vram,
    reset_peak_vram_stats,
)
from .settings import (
    ActualConfig,
    SftRunSettings,
    TrainProfile,
    build_actual_config,
    build_profile_record,
    build_train_profile,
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
from .source_checks import (
    check_record_source,
    count_source_statuses,
    find_stage_source_exclusion,
    keep_index_header_chunk_only_in_final,
)
from .source_statuses import SourceCheck, SourceStatusRow
from .training_log import TRAINER_END_LOG_FILENAME, TrainerEndLogCallback

FINAL_ADAPTER_DIRNAME = "final_adapter"
HUB_DOWNLOAD_DIRNAME = "hub_download"
FRAMEWORK_NAME = "unsloth"
TRAINING_METHOD = "8bit LoRA SFT"
MIN_FREE_VRAM_RATIO_FOR_NEXT_PROFILE = 0.9
VRAM_RELEASE_CHECK_NAME = "vram_released_after_oom"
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
OOM_SETTINGS_GUIDANCE = (
    "다시 시도하지 않고 끝낸다. 1번 설정 셀에서 micro_batch_size 를 줄이고 "
    "gradient_accumulation_steps 를 늘리거나(유효 배치 유지), "
    "lora_rank·lora_alpha 를 낮추거나, include_over_limit_samples=False 로 "
    "max_total_tokens 를 넘는 행을 제외한 뒤 1~8번 셀을 다시 실행해 새 실행을 시작한다."
)
RESTART_GUIDANCE = "런타임을 다시 시작한 뒤 1~8번 셀을 실행한다."
PREPARE_DATA_AGAIN_GUIDANCE = "7번 데이터 준비 셀을 다시 실행한 뒤 이 셀을 실행한다."


class PreparedDataMismatchError(Exception):
    pass


@dataclass(frozen=True)
class RunPaths:
    run_dir: Path
    run_id: str
    dataset_manifest_path: Path
    run_manifest_path: Path
    checkpoint_dir: Path
    final_adapter_dir: Path
    hub_download_dir: Path
    trainer_end_log_path: Path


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
class ProfileAttemptResult:
    status: AttemptOutcome
    run_paths: RunPaths
    session: TrainingSession | None
    message: str
    profile: TrainProfile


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
    profile: TrainProfile
    run_paths: RunPaths


def build_run_paths(run_dir: str | Path, output_root: str | Path) -> RunPaths:
    run_root = Path(run_dir)
    return RunPaths(
        run_dir=run_root,
        run_id=build_run_id(output_root, run_root),
        dataset_manifest_path=run_root / DATASET_MANIFEST_FILENAME,
        run_manifest_path=run_root / RUN_MANIFEST_FILENAME,
        checkpoint_dir=run_root / CHECKPOINT_DIRNAME,
        final_adapter_dir=run_root / FINAL_ADAPTER_DIRNAME,
        hub_download_dir=run_root / HUB_DOWNLOAD_DIRNAME,
        trainer_end_log_path=run_root / TRAINER_END_LOG_FILENAME,
    )


def build_profile_run_label(profile: TrainProfile) -> str:
    return (
        f"b{profile.micro_batch_size}x{profile.gradient_accumulation_steps}"
        f"-r{profile.lora_rank}"
    )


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


def _build_excluded_row(
    row_number: int,
    record: QaRecord,
    excluded_reason: ExcludedReason,
    source_check: SourceCheck | None,
) -> ExcludedRow:
    excluded_row = ExcludedRow(
        row_number=row_number,
        record_id=record.record_id,
        reason=f"{excluded_reason.code}: {excluded_reason.detail}",
        token_count=excluded_reason.token_count,
    )
    if source_check is not None:
        excluded_row["source"] = source_check.source
        excluded_row["source_status"] = source_check.status
    return excluded_row


def _classify_qa_record(
    row_number: int,
    qa_record: QaRecord,
    tokenizer: ChatTokenizer,
    settings: SftRunSettings,
    index_catalog: IndexChunkCatalog | None,
) -> PreparedRow | ExcludedRow:
    source_check = check_record_source(qa_record, index_catalog)
    if isinstance(source_check, ExcludedReason):
        return _build_excluded_row(row_number, qa_record, source_check, None)
    checked_record = dataclasses.replace(
        qa_record,
        source_check=keep_index_header_chunk_only_in_final(
            source_check, settings.training_stage
        ),
    )
    stage_exclusion = find_stage_source_exclusion(source_check, settings.training_stage)
    example = (
        stage_exclusion
        if stage_exclusion is not None
        else build_training_example(tokenizer, checked_record, settings)
    )
    if isinstance(example, ExcludedReason):
        return _build_excluded_row(row_number, checked_record, example, source_check)
    return PreparedRow(row_number=row_number, record=checked_record, example=example)


def _classify_source_row(
    source_row: SourceRow,
    tokenizer: ChatTokenizer,
    settings: SftRunSettings,
    index_catalog: IndexChunkCatalog | None,
) -> PreparedRow | ExcludedRow:
    if source_row.record is None:
        return ExcludedRow(
            row_number=source_row.row_number,
            record_id=None,
            reason=source_row.error or "parse_error",
            token_count=None,
        )
    missing_fields = find_missing_required_fields(source_row.record)
    if missing_fields:
        return ExcludedRow(
            row_number=source_row.row_number,
            record_id=None,
            reason=f"missing_fields: {missing_fields}",
            token_count=None,
        )
    return _classify_qa_record(
        source_row.row_number,
        build_qa_record(source_row.record),
        tokenizer,
        settings,
        index_catalog,
    )


def split_source_rows(
    source_rows: Sequence[SourceRow],
    tokenizer: ChatTokenizer,
    settings: SftRunSettings,
    index_catalog: IndexChunkCatalog | None = None,
) -> tuple[list[PreparedRow], list[ExcludedRow]]:
    prepared_rows: list[PreparedRow] = []
    excluded_rows: list[ExcludedRow] = []
    for source_row in source_rows:
        classified_row = _classify_source_row(
            source_row, tokenizer, settings, index_catalog
        )
        if isinstance(classified_row, PreparedRow):
            prepared_rows.append(classified_row)
        else:
            excluded_rows.append(classified_row)
    return prepared_rows, excluded_rows


def _count_excluded_reasons(excluded_rows: Sequence[ExcludedRow]) -> dict[str, int]:
    return dict(
        Counter(
            excluded_row["reason"].partition(":")[0] for excluded_row in excluded_rows
        )
    )


def _list_over_limit_rows(
    prepared_rows: Sequence[PreparedRow],
    excluded_rows: Sequence[ExcludedRow],
    selected_row_numbers: Sequence[int],
    max_total_tokens: int,
) -> list[OverLimitRow]:
    selected_numbers = set(selected_row_numbers)
    counted_rows = [
        *(
            (row.row_number, row.record.record_id, len(row.example.input_ids))
            for row in prepared_rows
        ),
        *(
            (row["row_number"], row["record_id"], token_count)
            for row in excluded_rows
            if (token_count := row["token_count"]) is not None
        ),
    ]
    return [
        OverLimitRow(
            row_number=row_number,
            record_id=record_id,
            token_count=token_count,
            included=row_number in selected_numbers,
        )
        for row_number, record_id, token_count in sorted(
            counted_rows, key=lambda counted_row: counted_row[0]
        )
        if token_count > max_total_tokens
    ]


def _list_source_status_rows(
    prepared_rows: Sequence[PreparedRow],
    excluded_rows: Sequence[ExcludedRow],
    selected_row_numbers: Sequence[int],
) -> list[SourceStatusRow]:
    selected_numbers = set(selected_row_numbers)
    status_rows = [
        SourceStatusRow(
            row_number=prepared_row.row_number,
            source=source_check.source,
            status=source_check.status,
            included=prepared_row.row_number in selected_numbers,
        )
        for prepared_row in prepared_rows
        if (source_check := prepared_row.record.source_check) is not None
    ]
    status_rows.extend(
        SourceStatusRow(
            row_number=excluded_row["row_number"],
            source=excluded_row["source"],
            status=excluded_row["source_status"],
            included=False,
        )
        for excluded_row in excluded_rows
        if "source" in excluded_row and "source_status" in excluded_row
    )
    return sorted(status_rows, key=lambda status_row: status_row["row_number"])


def summarize_dataset_rows(
    source_rows: Sequence[SourceRow],
    prepared_rows: Sequence[PreparedRow],
    excluded_rows: list[ExcludedRow],
    selected_row_numbers: Sequence[int],
    max_total_tokens: int,
) -> DatasetRowSummary:
    prepared_records = [prepared_row.record for prepared_row in prepared_rows]
    source_status_rows = _list_source_status_rows(
        prepared_rows, excluded_rows, selected_row_numbers
    )
    return DatasetRowSummary(
        total_samples=len(source_rows),
        valid_samples=len(prepared_rows),
        excluded_rows=excluded_rows,
        over_limit_rows=_list_over_limit_rows(
            prepared_rows, excluded_rows, selected_row_numbers, max_total_tokens
        ),
        conversation_turn_counts=count_conversation_turns(prepared_records),
        context_header_origins=count_context_header_origins(prepared_records),
        source_status_rows=source_status_rows,
        source_status_counts=count_source_statuses(source_status_rows),
    )


def _require_prepared_rows(
    settings: SftRunSettings,
    prepared_rows: Sequence[PreparedRow],
    excluded_rows: Sequence[ExcludedRow],
) -> None:
    if prepared_rows:
        return
    raise ValueError(
        f"{settings.dataset_path} 에 유효한 학습 행이 없다. 제외 사유별 행 수: "
        f"{_count_excluded_reasons(excluded_rows)}. 정답(answer 평문 또는 "
        "reference_answer 세 키 RAG JSON), doc_id, source 또는 company·doc_type, "
        "clarification 형식을 확인한다. training_stage='final' 이면 "
        "index_chunks_path 색인에 지문과 본문이 같은 청크가 있는 행이 있는지도 "
        "확인한다."
    )


def prepare_training_data(
    settings: SftRunSettings, tokenizer: ChatTokenizer
) -> PreparedData:
    index_catalog = load_index_chunk_catalog(settings)
    file_sha256 = compute_file_sha256(settings.dataset_path)
    source_rows = read_jsonl_rows(settings.dataset_path, settings.field_mapping)
    prepared_rows, excluded_rows = split_source_rows(
        source_rows, tokenizer, settings, index_catalog
    )
    _require_prepared_rows(settings, prepared_rows, excluded_rows)
    ordered_rows = order_training_rows(
        prepared_rows, settings.data_seed, settings.max_train_samples
    )
    template_alignment = verify_template_alignment(
        tokenizer, ordered_rows[0].record, ordered_rows[0].example, settings
    )
    if not template_alignment["passed"]:
        raise ValueError(f"학습·추론 템플릿 정렬 검사가 실패했다: {template_alignment}")
    longest_example_length = len(ordered_rows[0].example.input_ids)
    selected_row_numbers = [prepared_row.row_number for prepared_row in ordered_rows]
    row_summary = summarize_dataset_rows(
        source_rows,
        prepared_rows,
        excluded_rows,
        selected_row_numbers,
        settings.max_total_tokens,
    )
    return PreparedData(
        file_sha256=file_sha256,
        ordered_rows=ordered_rows,
        selected_row_numbers=selected_row_numbers,
        dataset_manifest=build_dataset_manifest(
            settings,
            DatasetDigests(
                file_sha256=file_sha256,
                training_examples_sha256=compute_training_examples_sha256(ordered_rows),
                index_chunks_file=(
                    None if index_catalog is None else index_catalog.source_file
                ),
            ),
            row_summary,
            datetime.now(UTC),
        ),
        template_alignment=template_alignment,
        end_of_turn_id=resolve_end_of_turn_id(tokenizer, settings.end_of_turn_token),
        longest_example_length=longest_example_length,
        training_max_length=max(settings.max_total_tokens, longest_example_length),
    )


def describe_index_change_since_preparation(
    settings: SftRunSettings, prepared_index_sha256: str | None
) -> str | None:
    current_index_sha256: str | None = None
    if settings.index_chunks_path:
        try:
            current_index_sha256 = read_index_file_sha256(settings.index_chunks_path)
        except IndexChunksReadError as error:
            return f"index_chunks_path 색인 파일을 읽지 못했다({error})"
    if current_index_sha256 == prepared_index_sha256:
        return None
    return (
        f"index_chunks_sha256: 준비 {prepared_index_sha256!r} / "
        f"현재 {current_index_sha256!r}"
    )


def list_prepared_data_changes(
    settings: SftRunSettings, dataset_manifest: DatasetManifest
) -> list[str]:
    prepared_stage = dataset_manifest.get("training_stage")
    changes: list[str] = []
    if prepared_stage != settings.training_stage:
        changes.append(
            f"training_stage: 준비 {prepared_stage!r} / "
            f"현재 {settings.training_stage!r}"
        )
    index_change = describe_index_change_since_preparation(
        settings, dataset_manifest.get("index_chunks_sha256")
    )
    if index_change is not None:
        changes.append(index_change)
    return changes


def ensure_prepared_data_matches_settings(
    settings: SftRunSettings, prepared: PreparedData
) -> None:
    changes = list_prepared_data_changes(settings, prepared.dataset_manifest)
    if changes:
        raise PreparedDataMismatchError(
            "준비한 학습 데이터가 지금 설정과 다르다. "
            f"{'; '.join(changes)}. {PREPARE_DATA_AGAIN_GUIDANCE}"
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
    profile: TrainProfile,
    run_paths: RunPaths,
    environment: SessionReport,
) -> RunManifest:
    return RunManifest(
        experiment_id=run_paths.run_id,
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
            settings, build_train_profile(settings), prepared.training_max_length
        ),
        actual_config=build_actual_config(
            settings, profile, prepared.training_max_length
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
    profile: TrainProfile,
    environment: SessionReport,
    run_label: str | None = None,
) -> RunPaths:
    run_dir = build_run_dir(
        settings.output_root,
        settings.run_name_prefix,
        settings.dataset_type,
        run_label or build_profile_run_label(profile),
        datetime.now(UTC),
    )
    run_paths = build_run_paths(run_dir, settings.output_root)
    run_paths.run_dir.parent.mkdir(parents=True, exist_ok=True)
    run_paths.run_dir.mkdir(exist_ok=False)
    write_json_atomically(run_paths.dataset_manifest_path, prepared.dataset_manifest)
    write_json_atomically(
        run_paths.run_manifest_path,
        build_initial_run_manifest(settings, prepared, profile, run_paths, environment),
    )
    return run_paths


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
        "base_weights_8bit_frozen",
        convert_passed_to_check_status(
            quantization_report["load_in_8bit"]
            and not quantization_report["load_in_4bit"]
            and quantization_report["linear_8bit_module_count"] > 0
            and quantization_report["int8_weight_module_count"]
            == quantization_report["linear_8bit_module_count"]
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
        TrainingProgressCallback(run_paths.run_manifest_path),
        TrainerEndLogCallback(run_paths.trainer_end_log_path),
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
        run_context.profile,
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
) -> ProfileAttemptResult:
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
        f"[{build_profile_run_label(run_context.profile)}] "
        f"{failure.outcome} ({failure.failure_stage}) "
        f"{failure.error_summary} "
        f"/ peak reserved {peak_vram['peak_reserved_gib']} GiB ({peak_vram['basis']})"
    )
    return ProfileAttemptResult(
        status=failure.outcome,
        run_paths=run_paths,
        session=None,
        message=message,
        profile=run_context.profile,
    )


def _finish_passed_attempt(
    run_context: TrainingRunContext,
    first_steps: FirstStepsResult,
    peak_vram: PeakVramReading,
) -> str:
    settings = run_context.settings
    profile = run_context.profile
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
        cast(JsonValue, {**outcome, "profile": build_profile_record(profile)}),
    )
    _record_batch_check(
        run_paths, run_context.prepared, profile, first_steps.captured_batch
    )
    _record_checkpoint_check(run_paths, "checkpoint_saved", outcome["global_step"])
    message = (
        f"[{build_profile_run_label(profile)}] "
        f"통과: global_step {outcome['global_step']}, "
        f"loss {outcome['final_loss']}"
        f" / peak reserved {peak_vram['peak_reserved_gib']} GiB ({peak_vram['basis']})"
    )
    return message


def _execute_profile_attempt(run_context: TrainingRunContext) -> ProfileAttemptResult:
    run_paths = run_context.run_paths
    reset_peak_vram_stats()
    loaded_session = load_attempt_session(
        run_context.settings,
        run_context.profile,
        run_context.tokenizer,
        run_context.prepared.training_max_length,
    )
    if isinstance(loaded_session, AttemptFailure):
        peak_vram = read_peak_vram(ATTEMPT_PEAK_VRAM_BASIS)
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
        return _finish_failed_attempt(run_context, failure, peak_vram, outcome)
    message = _finish_passed_attempt(run_context, first_steps, peak_vram)
    return ProfileAttemptResult(
        status="passed",
        run_paths=run_paths,
        session=loaded_session,
        message=message,
        profile=run_context.profile,
    )


def has_enough_free_vram(free_vram: FreeVramReport) -> bool:
    free_vram_gib = free_vram["free_vram_gib"]
    total_vram_gib = free_vram["total_vram_gib"]
    if free_vram_gib is None or not total_vram_gib:
        return True
    return free_vram_gib / total_vram_gib >= MIN_FREE_VRAM_RATIO_FOR_NEXT_PROFILE


def _record_vram_release_after_oom(run_paths: RunPaths) -> FreeVramReport:
    free_vram = release_gpu_memory()
    record_pipeline_check(
        run_paths.run_manifest_path,
        VRAM_RELEASE_CHECK_NAME,
        convert_passed_to_check_status(has_enough_free_vram(free_vram)),
        {
            **cast(dict[str, JsonValue], free_vram),
            "min_free_vram_ratio": MIN_FREE_VRAM_RATIO_FOR_NEXT_PROFILE,
        },
    )
    return free_vram


def build_oom_guidance(free_vram: FreeVramReport) -> str:
    if has_enough_free_vram(free_vram):
        return OOM_SETTINGS_GUIDANCE
    return (
        f"{OOM_SETTINGS_GUIDANCE} 정리 후 가용 VRAM {free_vram['free_vram_gib']}"
        f" / {free_vram['total_vram_gib']} GiB 가 90% 미만이다. {RESTART_GUIDANCE}"
    )


def run_profile_attempt(
    settings: SftRunSettings,
    tokenizer: PreTrainedTokenizerBase,
    prepared: PreparedData,
    environment: SessionReport,
) -> ProfileAttemptResult:
    ensure_prepared_data_matches_settings(settings, prepared)
    profile = build_train_profile(settings)
    run_paths = start_run(settings, prepared, profile, environment)
    try:
        attempt_result = _execute_profile_attempt(
            TrainingRunContext(
                settings=settings,
                tokenizer=tokenizer,
                prepared=prepared,
                profile=profile,
                run_paths=run_paths,
            )
        )
    except Exception:
        update_run_manifest(
            run_paths.run_manifest_path,
            {"status": "failed", "failure_stage": UNEXPECTED_FAILURE_STAGE},
        )
        raise
    if attempt_result.status != "oom":
        return attempt_result
    free_vram = _record_vram_release_after_oom(run_paths)
    return dataclasses.replace(
        attempt_result,
        message=f"{attempt_result.message}\n{build_oom_guidance(free_vram)}",
    )


def _resolve_resume_target(
    settings: SftRunSettings, attempt_result: ProfileAttemptResult | None
) -> tuple[RunPaths, TrainingSession | None]:
    if settings.resume_run_dir:
        return build_run_paths(settings.resume_run_dir, settings.output_root), None
    if attempt_result is None or attempt_result.status != "passed":
        raise ValueError(
            "재개할 실행이 없다. 8번 셀(프로필 시도)이 통과했는지 확인하거나 "
            "settings.resume_run_dir 에 실행 폴더를 적는다."
        )
    return attempt_result.run_paths, attempt_result.session


def _find_resumable_checkpoint(run_paths: RunPaths) -> tuple[str, list[str]]:
    selection = find_latest_complete_checkpoint(run_paths.checkpoint_dir)
    if selection.checkpoint_path is None:
        raise FileNotFoundError(
            f"{run_paths.checkpoint_dir} 에 재개용 파일이 모두 있는 체크포인트가 없다. "
            f"파일이 빠진 체크포인트: {selection.skipped_incomplete_checkpoints}"
        )
    return selection.checkpoint_path, selection.skipped_incomplete_checkpoints


def rebuild_train_profile(actual_config: ActualConfig) -> TrainProfile:
    return TrainProfile(
        micro_batch_size=actual_config["micro_batch_size"],
        gradient_accumulation_steps=actual_config["gradient_accumulation_steps"],
        lora_rank=actual_config["lora_rank"],
        lora_alpha=actual_config["lora_alpha"],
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
            callbacks=[
                TrainingProgressCallback(run_paths.run_manifest_path),
                TrainerEndLogCallback(run_paths.trainer_end_log_path),
            ],
            training_max_length=run_context.prepared.training_max_length,
        ),
        run_context.settings,
        run_context.profile,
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
    return reached_total_steps


def _load_matching_resume_session(
    run_context: TrainingRunContext,
    recorded_manifest: RunManifest,
    session: TrainingSession | None,
) -> TrainingSession:
    if session is None:
        session = load_training_session(
            run_context.settings,
            run_context.profile,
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
    attempt_result: ProfileAttemptResult | None,
) -> ResumeResult:
    ensure_prepared_data_matches_settings(settings, prepared)
    run_paths, session = _resolve_resume_target(settings, attempt_result)
    checkpoint_path, skipped_checkpoints = _find_resumable_checkpoint(run_paths)
    recorded_manifest = read_run_manifest(run_paths.run_manifest_path)
    profile = rebuild_train_profile(recorded_manifest["actual_config"])
    validate_resume_inputs(
        run_paths.run_dir,
        prepared.dataset_manifest,
        prepared.selected_row_numbers,
        build_actual_config(settings, profile, prepared.training_max_length),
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
        profile=profile,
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
