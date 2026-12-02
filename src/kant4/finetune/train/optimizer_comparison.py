import dataclasses
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import TypedDict, cast

from transformers import PreTrainedTokenizerBase

from .errors import WandbRunFinishError, WandbRunStartError
from .experiment_tracking import (
    WANDB_FINISH_ACTION,
    WANDB_START_ACTION,
    WandbRun,
    WandbRunRecord,
    WandbRunTarget,
    build_wandb_record,
    finish_wandb_run,
    read_wandb_api_key_or_none,
    record_wandb_failure,
    start_wandb_run,
)
from .hub_publishing import redact_secret
from .jsonl_source import JsonValue
from .manifests import (
    CheckStatus,
    format_utc_timestamp,
    read_run_manifest,
    update_run_manifest,
    write_json_atomically,
)
from .model_setup import (
    TrainingSession,
    release_gpu_memory,
    release_training_session,
    require_session_model,
)
from .oom_search import AttemptOutcome, build_run_id, choose_configured_profile
from .session_check import (
    FreeVramReport,
    PeakVramReading,
    SessionReport,
    read_peak_vram,
    reset_peak_vram_stats,
)
from .settings import (
    ProfileChoice,
    ProfileRecord,
    ReportTarget,
    SftRunSettings,
    build_actual_config,
    build_profile_record,
)
from .sft_training import (
    SftTrainerOptions,
    SftTrainerParts,
    TrainingOutcome,
    build_recording_collator,
    build_sft_trainer,
    run_trainer,
    summarize_exception,
)
from .smoke_pipeline import (
    UNEXPECTED_FAILURE_STAGE,
    AttemptFailure,
    PreparedData,
    ProfileSearchResult,
    RunPaths,
    convert_passed_to_check_status,
    load_attempt_session,
    rebuild_profile_choice,
    record_loaded_model,
    record_pipeline_check,
    start_run,
)
from .training_metrics import (
    COMPARISON_PEAK_VRAM_BASIS,
    LOAD_OOM_PEAK_VRAM_BASIS,
    TOKENS_PER_SECOND_BASIS,
    TRAINING_TIME_BASIS,
    StepMetric,
    StepMetricsCallback,
    TrainingThroughput,
    build_empty_throughput,
)

COMPARISON_LABEL = "optimizer-comparison"
EXPERIMENT_CHECK_NAME = "optimizer_experiment"
NO_PROFILE_MESSAGE = (
    "비교할 프로필이 없다. 8번 셀(프로필 탐색)을 통과시키거나 "
    "설정 셀의 profile_index 또는 CUSTOM_PROFILE_VALUES 를 채운다."
)

logger = logging.getLogger(__name__)


class MeasurementBasis(TypedDict):
    peak_vram: str
    training_time: str
    tokens_per_second: str


class OptimizerExperimentResult(TypedDict):
    optimizer: str
    run_id: str
    run_dir: str
    outcome: AttemptOutcome
    oom: bool
    failure_stage: str | None
    error_summary: str | None
    global_step: int
    final_loss: float | None
    training_time_seconds: float | None
    throughput: TrainingThroughput
    step_metrics: list[StepMetric]
    peak_vram: PeakVramReading
    free_vram_before_load: FreeVramReport
    wandb: WandbRunRecord


class OptimizerComparison(TypedDict):
    comparison_id: str
    created_at: str
    profile_label: str
    profile_index: int | None
    profile: ProfileRecord
    dataset_file_sha256: str
    train_samples: int
    comparison_steps: int
    learning_rate: float
    seed: int
    data_seed: int
    report_to: ReportTarget
    measurement_basis: MeasurementBasis
    experiments: list[OptimizerExperimentResult]
    failed_optimizers: list[str]


class ComparisonTableRow(TypedDict):
    optimizer: str
    outcome: AttemptOutcome
    oom: bool
    global_step: int
    final_loss: float | None
    final_grad_norm: float | None
    peak_allocated_gib: float | None
    peak_reserved_gib: float | None
    measured_training_seconds: float | None
    mean_step_seconds: float | None
    tokens_per_second: float | None
    wandb_status: CheckStatus


@dataclass(frozen=True)
class ComparisonContext:
    settings: SftRunSettings
    tokenizer: PreTrainedTokenizerBase
    prepared: PreparedData
    environment: SessionReport
    choice: ProfileChoice
    comparison_id: str
    wandb_api_key: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class OptimizerExperiment:
    optimizer: str
    settings: SftRunSettings
    run_paths: RunPaths
    free_vram_before_load: FreeVramReport


@dataclass(frozen=True)
class WandbTracking:
    run: WandbRun | None
    record: WandbRunRecord


def choose_comparison_profile(
    settings: SftRunSettings, search_result: ProfileSearchResult | None
) -> ProfileChoice:
    if (
        search_result is not None
        and search_result.status == "passed"
        and search_result.run_paths is not None
    ):
        passed_manifest = read_run_manifest(search_result.run_paths.run_manifest_path)
        return rebuild_profile_choice(passed_manifest["actual_config"])
    configured_choice = choose_configured_profile(settings)
    if configured_choice is None:
        raise ValueError(NO_PROFILE_MESSAGE)
    return configured_choice


def _release_search_session(search_result: ProfileSearchResult | None) -> None:
    if search_result is not None and search_result.session is not None:
        release_training_session(search_result.session)


def build_experiment_settings(
    settings: SftRunSettings, optimizer: str
) -> SftRunSettings:
    return dataclasses.replace(
        settings,
        run_name_prefix=f"{settings.run_name_prefix}-{optimizer}",
        optimizer=optimizer,
        total_steps=settings.comparison_steps,
        stop_after_checkpoint_step=None,
    )


def _build_comparison_path(settings: SftRunSettings, comparison_id: str) -> Path:
    return Path(settings.output_root) / f"{comparison_id}.json"


def _build_empty_comparison(context: ComparisonContext) -> OptimizerComparison:
    settings = context.settings
    return OptimizerComparison(
        comparison_id=context.comparison_id,
        created_at=format_utc_timestamp(datetime.now(UTC)),
        profile_label=context.choice.label,
        profile_index=context.choice.profile_index,
        profile=build_profile_record(context.choice.profile),
        dataset_file_sha256=context.prepared.file_sha256,
        train_samples=len(context.prepared.ordered_rows),
        comparison_steps=settings.comparison_steps,
        learning_rate=settings.learning_rate,
        seed=settings.seed,
        data_seed=settings.data_seed,
        report_to=settings.report_to,
        measurement_basis=MeasurementBasis(
            peak_vram=COMPARISON_PEAK_VRAM_BASIS,
            training_time=TRAINING_TIME_BASIS,
            tokens_per_second=TOKENS_PER_SECOND_BASIS,
        ),
        experiments=[],
        failed_optimizers=[],
    )


def _build_wandb_target(
    context: ComparisonContext, experiment: OptimizerExperiment
) -> WandbRunTarget:
    actual_config = build_actual_config(
        experiment.settings, context.choice, context.prepared.training_max_length
    )
    return WandbRunTarget(
        project=context.settings.wandb_project,
        group=context.comparison_id,
        name=experiment.run_paths.run_dir.name,
        config={
            **cast(dict[str, JsonValue], actual_config),
            "dataset_file_sha256": context.prepared.file_sha256,
            "train_samples": len(context.prepared.ordered_rows),
        },
    )


def _start_wandb_tracking(
    context: ComparisonContext, experiment: OptimizerExperiment
) -> WandbTracking:
    if context.wandb_api_key is None:
        return WandbTracking(run=None, record=build_wandb_record(None, "not_run"))
    target = _build_wandb_target(context, experiment)
    try:
        started_run = start_wandb_run(
            target, context.wandb_api_key, context.settings.wandb_timeout_seconds
        )
    except WandbRunStartError as error:
        failed_record = record_wandb_failure(
            build_wandb_record(target, "not_run"), WANDB_START_ACTION, error
        )
        return WandbTracking(run=None, record=failed_record)
    return WandbTracking(run=started_run, record=build_wandb_record(target, "passed"))


def _finish_wandb_tracking(
    context: ComparisonContext,
    tracking: WandbTracking,
    summary: dict[str, JsonValue],
    succeeded: bool,
) -> WandbRunRecord:
    if tracking.run is None or context.wandb_api_key is None:
        return tracking.record
    try:
        finish_wandb_run(tracking.run, summary, succeeded, context.wandb_api_key)
    except WandbRunFinishError as error:
        return record_wandb_failure(tracking.record, WANDB_FINISH_ACTION, error)
    return tracking.record


def _build_wandb_summary(result: OptimizerExperimentResult) -> dict[str, JsonValue]:
    return {
        "optimizer": result["optimizer"],
        "outcome": result["outcome"],
        "oom": result["oom"],
        "global_step": result["global_step"],
        "final_loss": result["final_loss"],
        "peak_vram_allocated_gib": result["peak_vram"]["peak_allocated_gib"],
        "peak_vram_reserved_gib": result["peak_vram"]["peak_reserved_gib"],
        "peak_vram_basis": result["peak_vram"]["basis"],
        **cast(dict[str, JsonValue], result["throughput"]),
    }


def _build_trainer_options(
    experiment: OptimizerExperiment, tracking: WandbTracking
) -> SftTrainerOptions:
    return SftTrainerOptions(
        report_to="none" if tracking.run is None else "wandb",
        run_name=experiment.run_paths.run_dir.name,
        save_checkpoints=False,
        count_non_padding_tokens=True,
    )


def _run_experiment_trainer(
    context: ComparisonContext,
    experiment: OptimizerExperiment,
    session: TrainingSession,
    trainer_options: SftTrainerOptions,
) -> tuple[TrainingOutcome, StepMetricsCallback]:
    metrics_callback = StepMetricsCallback()
    build_trainer = partial(
        build_sft_trainer,
        SftTrainerParts(
            model=require_session_model(session),
            tokenizer=context.tokenizer,
            ordered_rows=context.prepared.ordered_rows,
            collator=build_recording_collator(context.tokenizer),
            callbacks=[metrics_callback],
            training_max_length=context.prepared.training_max_length,
        ),
        experiment.settings,
        context.choice.profile,
        experiment.run_paths.checkpoint_dir,
        trainer_options,
    )
    update_run_manifest(experiment.run_paths.run_manifest_path, {"status": "running"})
    outcome = run_trainer(build_trainer, None, experiment.settings.total_steps)
    return outcome, metrics_callback


def _decide_failure_stage(outcome: TrainingOutcome) -> str | None:
    if outcome["outcome"] == "passed":
        return None
    if outcome["outcome"] == "oom" or outcome["first_step_passed"]:
        return "training"
    return "first_step"


def _build_trained_result(
    experiment: OptimizerExperiment,
    outcome: TrainingOutcome,
    metrics_callback: StepMetricsCallback,
    tracking: WandbTracking,
    peak_vram: PeakVramReading,
) -> OptimizerExperimentResult:
    return OptimizerExperimentResult(
        optimizer=experiment.optimizer,
        run_id=experiment.run_paths.run_dir.name,
        run_dir=str(experiment.run_paths.run_dir),
        outcome=outcome["outcome"],
        oom=outcome["outcome"] == "oom",
        failure_stage=_decide_failure_stage(outcome),
        error_summary=outcome["error_summary"],
        global_step=outcome["global_step"],
        final_loss=outcome["final_loss"],
        training_time_seconds=outcome["training_time_seconds"],
        throughput=metrics_callback.summarize_throughput(),
        step_metrics=metrics_callback.step_metrics,
        peak_vram=peak_vram,
        free_vram_before_load=experiment.free_vram_before_load,
        wandb=tracking.record,
    )


def _build_untrained_result(
    experiment: OptimizerExperiment,
    failure: AttemptFailure,
    peak_vram: PeakVramReading,
    wandb_record: WandbRunRecord,
) -> OptimizerExperimentResult:
    return OptimizerExperimentResult(
        optimizer=experiment.optimizer,
        run_id=experiment.run_paths.run_dir.name,
        run_dir=str(experiment.run_paths.run_dir),
        outcome=failure.outcome,
        oom=failure.outcome == "oom",
        failure_stage=failure.failure_stage,
        error_summary=failure.error_summary,
        global_step=0,
        final_loss=None,
        training_time_seconds=None,
        throughput=build_empty_throughput(),
        step_metrics=[],
        peak_vram=peak_vram,
        free_vram_before_load=experiment.free_vram_before_load,
        wandb=wandb_record,
    )


def _build_unexpected_failure_result(
    context: ComparisonContext,
    experiment: OptimizerExperiment,
    error: Exception,
    wandb_record: WandbRunRecord,
) -> OptimizerExperimentResult:
    logger.warning(
        "Optimizer 비교 실험을 실패로 기록하고 다음 실험으로 넘어간다 "
        "action=%s optimizer=%s error=%s",
        EXPERIMENT_CHECK_NAME,
        experiment.optimizer,
        type(error).__name__,
    )
    failure = AttemptFailure(
        outcome="failed",
        failure_stage=UNEXPECTED_FAILURE_STAGE,
        error_summary=redact_secret(
            summarize_exception(error), context.wandb_api_key or ""
        ),
    )
    return _build_untrained_result(
        experiment, failure, read_peak_vram(COMPARISON_PEAK_VRAM_BASIS), wandb_record
    )


def _train_loaded_session(
    context: ComparisonContext,
    experiment: OptimizerExperiment,
    session: TrainingSession,
) -> OptimizerExperimentResult:
    record_loaded_model(experiment.run_paths, session)
    reset_peak_vram_stats()
    tracking = _start_wandb_tracking(context, experiment)
    try:
        outcome, metrics_callback = _run_experiment_trainer(
            context, experiment, session, _build_trainer_options(experiment, tracking)
        )
    except Exception as error:
        return _build_unexpected_failure_result(
            context,
            experiment,
            error,
            _finish_wandb_tracking(context, tracking, {}, succeeded=False),
        )
    result = _build_trained_result(
        experiment,
        outcome,
        metrics_callback,
        tracking,
        read_peak_vram(COMPARISON_PEAK_VRAM_BASIS),
    )
    result["wandb"] = _finish_wandb_tracking(
        context,
        tracking,
        _build_wandb_summary(result),
        succeeded=result["outcome"] == "passed",
    )
    return result


def _record_experiment_result(
    run_paths: RunPaths, result: OptimizerExperimentResult
) -> None:
    completed = result["outcome"] == "passed"
    update_run_manifest(
        run_paths.run_manifest_path,
        {
            "status": "completed" if completed else "failed",
            "failure_stage": result["failure_stage"],
            "training_steps": result["global_step"],
            "final_loss": result["final_loss"],
            "training_time_seconds": result["training_time_seconds"],
            "peak_vram_gib": result["peak_vram"]["peak_reserved_gib"],
            "peak_vram_basis": result["peak_vram"]["basis"],
        },
    )
    record_pipeline_check(
        run_paths.run_manifest_path,
        EXPERIMENT_CHECK_NAME,
        convert_passed_to_check_status(completed),
        cast(JsonValue, result),
    )


def _execute_experiment(
    context: ComparisonContext, experiment: OptimizerExperiment
) -> OptimizerExperimentResult:
    reset_peak_vram_stats()
    loaded_session = load_attempt_session(
        experiment.settings,
        context.choice.profile,
        context.tokenizer,
        context.prepared.training_max_length,
    )
    if isinstance(loaded_session, AttemptFailure):
        return _build_untrained_result(
            experiment,
            loaded_session,
            read_peak_vram(LOAD_OOM_PEAK_VRAM_BASIS),
            build_wandb_record(None, "not_run"),
        )
    try:
        return _train_loaded_session(context, experiment, loaded_session)
    finally:
        release_training_session(loaded_session)


def _run_optimizer_experiment(
    context: ComparisonContext, optimizer: str
) -> OptimizerExperimentResult:
    experiment_settings = build_experiment_settings(context.settings, optimizer)
    free_vram_before_load = release_gpu_memory()
    run_paths = start_run(
        experiment_settings, context.prepared, context.choice, context.environment
    )
    experiment = OptimizerExperiment(
        optimizer=optimizer,
        settings=experiment_settings,
        run_paths=run_paths,
        free_vram_before_load=free_vram_before_load,
    )
    try:
        result = _execute_experiment(context, experiment)
    except Exception as error:
        result = _build_unexpected_failure_result(
            context, experiment, error, build_wandb_record(None, "not_run")
        )
    _record_experiment_result(run_paths, result)
    return result


def run_optimizer_comparison(
    settings: SftRunSettings,
    tokenizer: PreTrainedTokenizerBase,
    prepared: PreparedData,
    environment: SessionReport,
    search_result: ProfileSearchResult | None,
) -> OptimizerComparison:
    choice = choose_comparison_profile(settings, search_result)
    _release_search_session(search_result)
    context = ComparisonContext(
        settings=settings,
        tokenizer=tokenizer,
        prepared=prepared,
        environment=environment,
        choice=choice,
        comparison_id=build_run_id(
            settings.run_name_prefix,
            settings.dataset_type,
            COMPARISON_LABEL,
            datetime.now(UTC),
        ),
        wandb_api_key=(
            read_wandb_api_key_or_none(settings.wandb_api_key_secret_name)
            if settings.report_to == "wandb"
            else None
        ),
    )
    comparison = _build_empty_comparison(context)
    comparison_path = _build_comparison_path(settings, context.comparison_id)
    for optimizer in settings.comparison_optimizers:
        result = _run_optimizer_experiment(context, optimizer)
        comparison["experiments"].append(result)
        if result["outcome"] == "failed":
            comparison["failed_optimizers"].append(optimizer)
        write_json_atomically(comparison_path, comparison)
    return comparison


def _read_final_grad_norm(step_metrics: list[StepMetric]) -> float | None:
    return step_metrics[-1]["grad_norm"] if step_metrics else None


def build_comparison_table_rows(
    comparison: OptimizerComparison,
) -> list[ComparisonTableRow]:
    return [
        ComparisonTableRow(
            optimizer=experiment["optimizer"],
            outcome=experiment["outcome"],
            oom=experiment["oom"],
            global_step=experiment["global_step"],
            final_loss=experiment["final_loss"],
            final_grad_norm=_read_final_grad_norm(experiment["step_metrics"]),
            peak_allocated_gib=experiment["peak_vram"]["peak_allocated_gib"],
            peak_reserved_gib=experiment["peak_vram"]["peak_reserved_gib"],
            measured_training_seconds=experiment["throughput"][
                "measured_training_seconds"
            ],
            mean_step_seconds=experiment["throughput"]["mean_step_seconds"],
            tokens_per_second=experiment["throughput"]["tokens_per_second"],
            wandb_status=experiment["wandb"]["status"],
        )
        for experiment in comparison["experiments"]
    ]
