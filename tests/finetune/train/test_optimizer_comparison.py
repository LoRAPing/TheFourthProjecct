import dataclasses
import json
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from peft import PeftModel
from transformers import (
    PreTrainedTokenizerBase,
    PreTrainedTokenizerFast,
    Trainer,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)
from trl.trainer.sft_trainer import SFTTrainer

from kant4.finetune.train import optimizer_comparison, sft_training, smoke_pipeline
from kant4.finetune.train.manifests import read_run_manifest
from kant4.finetune.train.model_setup import TrainingSession, WeightIdentity
from kant4.finetune.train.oom_search import AttemptOutcome
from kant4.finetune.train.optimizer_comparison import (
    OptimizerComparison,
    build_comparison_table_rows,
    build_experiment_settings,
    choose_comparison_profile,
    run_optimizer_comparison,
)
from kant4.finetune.train.session_check import PeakVramReading, SessionReport
from kant4.finetune.train.settings import (
    SftRunSettings,
    TrainProfile,
    build_actual_config,
    build_train_profile,
)
from kant4.finetune.train.sft_training import (
    SftTrainerOptions,
    SftTrainerParts,
    TrainingOutcome,
    find_latest_checkpoint,
)
from kant4.finetune.train.smoke_pipeline import (
    PreparedData,
    PreparedDataMismatchError,
    ProfileAttemptResult,
    build_run_paths,
    prepare_training_data,
    start_run,
)
from kant4.finetune.train.training_metrics import StepMetricsCallback
from tests.finetune.train.conftest import build_run_dir_at_fixed_time
from tests.finetune.train.fakes import FakeWandbModule
from tests.finetune.train.stack_builders import QUANTIZATION_STUB, TRAINABLE_STUB

WANDB_KEY = "wandb-secret-key-0123456789"
FAKE_STEP_SECONDS = 2.0
FAKE_TOKENS_PER_STEP = 400


@dataclass(frozen=True)
class FakeComparisonTrainer:
    trainer_parts: SftTrainerParts
    settings: SftRunSettings
    profile: TrainProfile
    trainer_options: SftTrainerOptions


@dataclass
class FakeComparisonCalls:
    loads: list[TrainProfile] = field(default_factory=list[TrainProfile])
    trainers: list[FakeComparisonTrainer] = field(
        default_factory=list[FakeComparisonTrainer]
    )
    trainer_outcomes: list[TrainingOutcome] = field(
        default_factory=list[TrainingOutcome]
    )
    released_sessions: int = 0


def build_stub_session(model: PeftModel) -> TrainingSession:
    return TrainingSession(
        model=model,
        weight_identity=WeightIdentity("Qwen/Qwen3-14B", "a" * 40),
        quantization_report=QUANTIZATION_STUB,
        trainable_report=TRAINABLE_STUB,
    )


def build_raised_error_outcome(error_message: str) -> TrainingOutcome:
    return TrainingOutcome(
        outcome="failed",
        global_step=0,
        final_loss=None,
        first_step_passed=False,
        training_time_seconds=0.0,
        error_summary=error_message,
    )


def build_outcome(outcome: AttemptOutcome, global_step: int) -> TrainingOutcome:
    return TrainingOutcome(
        outcome=outcome,
        global_step=global_step,
        final_loss=1.5 if global_step else None,
        first_step_passed=global_step >= 1,
        training_time_seconds=7.5,
        error_summary="OutOfMemoryError: CUDA out of memory"
        if outcome == "oom"
        else None,
    )


def drive_metrics_callbacks(trainer: FakeComparisonTrainer, global_step: int) -> None:
    arguments = TrainingArguments(output_dir=str(trainer.settings.output_root))
    clock_readings = iter([FAKE_STEP_SECONDS * step for step in range(global_step + 1)])
    for callback in trainer.trainer_parts.callbacks:
        if isinstance(callback, StepMetricsCallback):
            callback.clock = lambda: next(clock_readings)
            callback.on_train_begin(arguments, TrainerState(), TrainerControl())
            for step in range(1, global_step + 1):
                state = TrainerState(
                    global_step=step, num_input_tokens_seen=FAKE_TOKENS_PER_STEP * step
                )
                callback.on_step_end(arguments, state, TrainerControl())
                callback.on_log(
                    arguments,
                    state,
                    TrainerControl(),
                    logs={"loss": 3.0 - step * 0.5, "grad_norm": 0.1 * step},
                )


def apply_next_fake_training_outcome(
    calls: FakeComparisonCalls, trainer: FakeComparisonTrainer
) -> TrainingOutcome:
    outcome = calls.trainer_outcomes.pop(0)
    if outcome["outcome"] == "failed" and outcome["error_summary"] is not None:
        raise ValueError(outcome["error_summary"])
    drive_metrics_callbacks(trainer, outcome["global_step"])
    return outcome


def read_fake_peak_vram(basis_description: str) -> PeakVramReading:
    return PeakVramReading(
        peak_reserved_gib=20.5, peak_allocated_gib=18.25, basis=basis_description
    )


@pytest.fixture
def comparison_settings(smoke_settings: SftRunSettings) -> SftRunSettings:
    return dataclasses.replace(
        smoke_settings,
        micro_batch_size=4,
        gradient_accumulation_steps=4,
        comparison_optimizers=("adamw_torch", "adamw_8bit"),
        comparison_steps=3,
    )


@pytest.fixture
def tiny_prepared(
    smoke_settings: SftRunSettings, tiny_chat_tokenizer: PreTrainedTokenizerFast
) -> PreparedData:
    return prepare_training_data(smoke_settings, tiny_chat_tokenizer)


@pytest.fixture
def fake_comparison(
    monkeypatch: pytest.MonkeyPatch, tiny_lora_model_factory: Callable[[], PeftModel]
) -> FakeComparisonCalls:
    calls = FakeComparisonCalls()

    def load_stub_session(
        settings: SftRunSettings,
        profile: TrainProfile,
        tokenizer: PreTrainedTokenizerBase,
        training_max_length: int,
    ) -> TrainingSession:
        calls.loads.append(profile)
        return build_stub_session(tiny_lora_model_factory())

    def build_fake_trainer(
        trainer_parts: SftTrainerParts,
        settings: SftRunSettings,
        profile: TrainProfile,
        checkpoint_dir: str | Path,
        trainer_options: SftTrainerOptions,
    ) -> FakeComparisonTrainer:
        trainer = FakeComparisonTrainer(
            trainer_parts, settings, profile, trainer_options
        )
        calls.trainers.append(trainer)
        return trainer

    def run_fake_trainer(
        build_trainer: Callable[[], FakeComparisonTrainer],
        checkpoint: str | None,
        expected_global_step: int,
    ) -> TrainingOutcome:
        return apply_next_fake_training_outcome(calls, build_trainer())

    def count_released_session(session: TrainingSession) -> None:
        calls.released_sessions += 1
        session.model = None

    monkeypatch.setattr(smoke_pipeline, "load_training_session", load_stub_session)
    monkeypatch.setattr(optimizer_comparison, "build_sft_trainer", build_fake_trainer)
    monkeypatch.setattr(optimizer_comparison, "run_trainer", run_fake_trainer)
    monkeypatch.setattr(optimizer_comparison, "read_peak_vram", read_fake_peak_vram)
    monkeypatch.setattr(
        optimizer_comparison, "release_training_session", count_released_session
    )
    return calls


@dataclass(frozen=True)
class ComparisonInputs:
    settings: SftRunSettings
    tokenizer: PreTrainedTokenizerFast
    prepared: PreparedData
    environment: SessionReport


@pytest.fixture
def comparison_inputs(
    comparison_settings: SftRunSettings,
    tiny_chat_tokenizer: PreTrainedTokenizerFast,
    tiny_prepared: PreparedData,
    session_report_stub: SessionReport,
) -> ComparisonInputs:
    return ComparisonInputs(
        settings=comparison_settings,
        tokenizer=tiny_chat_tokenizer,
        prepared=tiny_prepared,
        environment=session_report_stub,
    )


def run_comparison(
    comparison_inputs: ComparisonInputs,
    settings: SftRunSettings | None = None,
    attempt_result: ProfileAttemptResult | None = None,
) -> OptimizerComparison:
    return run_optimizer_comparison(
        settings or comparison_inputs.settings,
        comparison_inputs.tokenizer,
        comparison_inputs.prepared,
        comparison_inputs.environment,
        attempt_result,
    )


def read_output_texts(output_root: str) -> str:
    return "\n".join(
        path.read_text(encoding="utf-8") for path in Path(output_root).rglob("*.json")
    )


def test_build_experiment_settings_changes_only_optimizer_and_steps(
    comparison_settings: SftRunSettings,
) -> None:
    experiment_settings = build_experiment_settings(comparison_settings, "adamw_8bit")

    assert experiment_settings == dataclasses.replace(
        comparison_settings,
        optimizer="adamw_8bit",
        total_steps=3,
        stop_after_checkpoint_step=None,
    )


def test_choose_comparison_profile_prefers_passed_attempt_then_settings(
    comparison_settings: SftRunSettings,
    tiny_prepared: PreparedData,
    session_report_stub: SessionReport,
) -> None:
    attempted_profile = TrainProfile(1, 16, 64, 64)
    run_paths = start_run(
        comparison_settings, tiny_prepared, attempted_profile, session_report_stub
    )
    passed_attempt = ProfileAttemptResult(
        "passed", run_paths, None, "통과", attempted_profile
    )
    oom_attempt = ProfileAttemptResult("oom", run_paths, None, "OOM", attempted_profile)

    assert choose_comparison_profile(comparison_settings, passed_attempt) == (
        attempted_profile
    )
    assert choose_comparison_profile(comparison_settings, oom_attempt) == (
        TrainProfile(4, 4, 64, 64)
    )
    assert choose_comparison_profile(comparison_settings, None) == (
        TrainProfile(4, 4, 64, 64)
    )


def test_run_optimizer_comparison_records_each_optimizer_and_keeps_profile_on_oom(
    fake_comparison: FakeComparisonCalls,
    comparison_inputs: ComparisonInputs,
) -> None:
    fake_comparison.trainer_outcomes = [
        build_outcome("passed", 3),
        build_outcome("oom", 1),
    ]

    comparison = run_comparison(comparison_inputs)

    assert fake_comparison.loads == [TrainProfile(4, 4, 64, 64)] * 2
    assert fake_comparison.released_sessions == 2
    assert [trainer.trainer_options for trainer in fake_comparison.trainers] == [
        SftTrainerOptions(
            report_to="none",
            run_name=experiment["run_id"],
            save_checkpoints=False,
            count_non_padding_tokens=True,
        )
        for experiment in comparison["experiments"]
    ]
    assert [trainer.settings.optimizer for trainer in fake_comparison.trainers] == [
        "adamw_torch",
        "adamw_8bit",
    ]
    passed_result, oom_result = comparison["experiments"]
    assert (passed_result["outcome"], passed_result["oom"]) == ("passed", False)
    assert (oom_result["outcome"], oom_result["oom"]) == ("oom", True)
    assert oom_result["failure_stage"] == "training"
    assert [metric["loss"] for metric in passed_result["step_metrics"]] == [
        2.5,
        2.0,
        1.5,
    ]
    assert passed_result["throughput"] == {
        "measured_training_seconds": 6.0,
        "mean_step_seconds": 2.0,
        "non_padding_tokens": 1200,
        "tokens_per_second": 200.0,
    }
    assert passed_result["peak_vram"]["peak_allocated_gib"] == 18.25
    assert passed_result["peak_vram"]["basis"].startswith("torch.cuda.reset_peak")
    assert passed_result["wandb"]["status"] == "not_run"


def test_run_optimizer_comparison_writes_manifests_and_comparison_json(
    monkeypatch: pytest.MonkeyPatch,
    fake_comparison: FakeComparisonCalls,
    comparison_inputs: ComparisonInputs,
) -> None:
    monkeypatch.setattr(smoke_pipeline, "build_run_dir", build_run_dir_at_fixed_time)
    monkeypatch.setattr(
        optimizer_comparison, "build_run_dir", build_run_dir_at_fixed_time
    )
    fake_comparison.trainer_outcomes = [
        build_outcome("passed", 3),
        build_outcome("oom", 1),
    ]

    comparison = run_comparison(comparison_inputs)

    passed_result, oom_result = comparison["experiments"]
    date_dir = Path(comparison_inputs.settings.output_root) / "lora-sft" / "20261203"
    comparison_path = date_dir / "151500-raw_test-optimizer-comparison.json"
    assert comparison["comparison_id"] == (
        "lora-sft-20261203-151500-raw_test-optimizer-comparison"
    )
    assert json.loads(comparison_path.read_text(encoding="utf-8")) == comparison
    assert passed_result["run_dir"] == str(
        date_dir / "151500-raw_test-adamw_torch-b4x4-r64"
    )
    assert passed_result["run_id"] == (
        "lora-sft-20261203-151500-raw_test-adamw_torch-b4x4-r64"
    )
    passed_manifest = read_run_manifest(
        Path(passed_result["run_dir"]) / "run_manifest.json"
    )
    oom_manifest = read_run_manifest(Path(oom_result["run_dir"]) / "run_manifest.json")
    assert passed_manifest["actual_config"]["optimizer"] == "adamw_torch"
    assert passed_manifest["actual_config"]["total_steps"] == 3
    assert (passed_manifest["status"], passed_manifest["peak_vram_gib"]) == (
        "completed",
        20.5,
    )
    assert (oom_manifest["status"], oom_manifest["failure_stage"]) == (
        "failed",
        "training",
    )
    assert oom_manifest["pipeline_checks"]["optimizer_experiment"]["detail"] == (
        oom_result
    )
    assert not (
        Path(comparison_inputs.settings.output_root) / "oom_attempts.json"
    ).exists()


def test_run_optimizer_comparison_records_model_load_oom_and_continues(
    monkeypatch: pytest.MonkeyPatch,
    fake_comparison: FakeComparisonCalls,
    comparison_inputs: ComparisonInputs,
    tiny_lora_model_factory: Callable[[], PeftModel],
) -> None:
    load_results: list[RuntimeError | TrainingSession] = [
        RuntimeError("CUDA out of memory while loading"),
        build_stub_session(tiny_lora_model_factory()),
    ]

    def load_or_raise(
        settings: SftRunSettings,
        profile: TrainProfile,
        tokenizer: PreTrainedTokenizerBase,
        training_max_length: int,
    ) -> TrainingSession:
        load_result = load_results.pop(0)
        if isinstance(load_result, RuntimeError):
            raise load_result
        return load_result

    monkeypatch.setattr(smoke_pipeline, "load_training_session", load_or_raise)
    fake_comparison.trainer_outcomes = [build_outcome("passed", 3)]

    comparison = run_comparison(comparison_inputs)

    load_oom_result, passed_result = comparison["experiments"]
    assert (load_oom_result["oom"], load_oom_result["failure_stage"]) == (
        True,
        "model_load",
    )
    assert (load_oom_result["global_step"], load_oom_result["step_metrics"]) == (0, [])
    assert passed_result["outcome"] == "passed"
    assert len(fake_comparison.trainers) == 1


def test_run_optimizer_comparison_logs_to_wandb_without_leaking_key(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    fake_colab_secrets: dict[str, str],
    fake_comparison: FakeComparisonCalls,
    comparison_inputs: ComparisonInputs,
) -> None:
    fake_colab_secrets["WANDB_API_KEY"] = WANDB_KEY
    fake_wandb = FakeWandbModule()
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb.build_module())
    wandb_settings = dataclasses.replace(comparison_inputs.settings, report_to="wandb")
    fake_comparison.trainer_outcomes = [
        build_outcome("passed", 3),
        build_outcome("oom", 1),
    ]

    with caplog.at_level(logging.DEBUG):
        comparison = run_comparison(comparison_inputs, wandb_settings)

    started_runs = fake_wandb.started_runs
    assert [run.init_arguments["name"] for run in started_runs] == [
        experiment["run_id"] for experiment in comparison["experiments"]
    ]
    assert all("adamw" in str(run.init_arguments["name"]) for run in started_runs)
    assert {run.init_arguments["group"] for run in started_runs} == {
        comparison["comparison_id"]
    }
    assert [run.exit_codes for run in started_runs] == [[0], [1]]
    assert started_runs[0].summary.values["tokens_per_second"] == 200.0
    assert started_runs[1].summary.values["oom"] is True
    assert [
        trainer.trainer_options.report_to for trainer in fake_comparison.trainers
    ] == [
        "wandb",
        "wandb",
    ]
    assert [
        experiment["wandb"]["status"] for experiment in comparison["experiments"]
    ] == [
        "passed",
        "passed",
    ]
    assert WANDB_KEY not in read_output_texts(wandb_settings.output_root)
    assert WANDB_KEY not in repr(comparison)
    assert WANDB_KEY not in caplog.text


def test_run_optimizer_comparison_trains_without_wandb_when_init_fails(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    fake_colab_secrets: dict[str, str],
    fake_comparison: FakeComparisonCalls,
    comparison_inputs: ComparisonInputs,
) -> None:
    fake_colab_secrets["WANDB_API_KEY"] = WANDB_KEY
    fake_wandb = FakeWandbModule(init_error=RuntimeError(f"bad key {WANDB_KEY}"))
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb.build_module())
    wandb_settings = dataclasses.replace(
        comparison_inputs.settings,
        report_to="wandb",
        comparison_optimizers=("adamw_torch",),
    )
    fake_comparison.trainer_outcomes = [build_outcome("passed", 3)]

    with caplog.at_level(logging.WARNING):
        comparison = run_comparison(comparison_inputs, wandb_settings)

    wandb_record = comparison["experiments"][0]["wandb"]
    assert (wandb_record["status"], wandb_record["failed_action"]) == (
        "failed",
        "wandb_init",
    )
    assert wandb_record["error_summary"] == "RuntimeError: bad key ***"
    assert fake_comparison.trainers[0].trainer_options.report_to == "none"
    assert "action=wandb_init error=WandbRunStartError" in caplog.text
    assert WANDB_KEY not in read_output_texts(wandb_settings.output_root)
    assert WANDB_KEY not in caplog.text


def test_run_optimizer_comparison_releases_attempt_session_first(
    fake_comparison: FakeComparisonCalls,
    comparison_inputs: ComparisonInputs,
    tiny_lora_model_factory: Callable[[], PeftModel],
) -> None:
    attempt_session = build_stub_session(tiny_lora_model_factory())
    attempt_result = ProfileAttemptResult(
        "oom",
        build_run_paths(
            Path(comparison_inputs.settings.output_root) / "oom-run",
            comparison_inputs.settings.output_root,
        ),
        attempt_session,
        "OOM",
        build_train_profile(comparison_inputs.settings),
    )
    single_settings = dataclasses.replace(
        comparison_inputs.settings, comparison_optimizers=("adamw_torch",)
    )
    fake_comparison.trainer_outcomes = [build_outcome("passed", 3)]

    run_comparison(comparison_inputs, single_settings, attempt_result)

    assert attempt_session.model is None
    assert fake_comparison.released_sessions == 2


def test_build_comparison_table_rows_flattens_measurements(
    fake_comparison: FakeComparisonCalls,
    comparison_inputs: ComparisonInputs,
) -> None:
    fake_comparison.trainer_outcomes = [
        build_outcome("passed", 3),
        build_outcome("oom", 1),
    ]
    comparison = run_comparison(comparison_inputs)

    table_rows = build_comparison_table_rows(comparison)

    assert table_rows[0] == {
        "optimizer": "adamw_torch",
        "outcome": "passed",
        "oom": False,
        "global_step": 3,
        "final_loss": 1.5,
        "final_grad_norm": pytest.approx(0.3),
        "peak_allocated_gib": 18.25,
        "peak_reserved_gib": 20.5,
        "measured_training_seconds": 6.0,
        "mean_step_seconds": 2.0,
        "tokens_per_second": 200.0,
        "wandb_status": "not_run",
    }
    assert (table_rows[1]["optimizer"], table_rows[1]["oom"]) == ("adamw_8bit", True)


def test_optimizer_comparison_trains_tiny_model_and_counts_non_padding_tokens_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
    comparison_inputs: ComparisonInputs,
    tiny_lora_model_factory: Callable[[], PeftModel],
) -> None:
    def load_tiny_session(
        settings: SftRunSettings,
        profile: TrainProfile,
        tokenizer: PreTrainedTokenizerBase,
        training_max_length: int,
    ) -> TrainingSession:
        return build_stub_session(tiny_lora_model_factory())

    monkeypatch.setattr(SFTTrainer, "compute_loss", Trainer.compute_loss)
    monkeypatch.setattr(smoke_pipeline, "load_training_session", load_tiny_session)
    cpu_settings = dataclasses.replace(
        comparison_inputs.settings,
        micro_batch_size=8,
        gradient_accumulation_steps=2,
        comparison_optimizers=("adamw_torch", "sgd"),
        comparison_steps=2,
    )

    comparison = run_comparison(comparison_inputs, cpu_settings)

    all_epoch_tokens = sum(
        sum(prepared_row.example.attention_mask)
        for prepared_row in comparison_inputs.prepared.ordered_rows
    )
    for experiment in comparison["experiments"]:
        assert experiment["outcome"] == "passed", experiment["error_summary"]
        assert [metric["step"] for metric in experiment["step_metrics"]] == [1, 2]
        assert all(metric["loss"] is not None for metric in experiment["step_metrics"])
        assert experiment["throughput"]["non_padding_tokens"] == 2 * all_epoch_tokens
        assert (
            find_latest_checkpoint(Path(experiment["run_dir"]) / "checkpoints") is None
        )
        run_manifest = read_run_manifest(
            Path(experiment["run_dir"]) / "run_manifest.json"
        )
        assert run_manifest["actual_config"] == build_actual_config(
            build_experiment_settings(cpu_settings, experiment["optimizer"]),
            build_train_profile(cpu_settings),
            comparison_inputs.prepared.training_max_length,
        )


@dataclass
class StateOnlyTrainer:
    state: TrainerState

    def train(self, resume_from_checkpoint: str | None = None) -> None:
        return None


def test_run_optimizer_comparison_records_trainer_build_oom_and_continues(
    monkeypatch: pytest.MonkeyPatch,
    fake_comparison: FakeComparisonCalls,
    comparison_inputs: ComparisonInputs,
) -> None:
    build_results: list[RuntimeError | StateOnlyTrainer] = [
        RuntimeError("CUDA out of memory while building trainer"),
        StateOnlyTrainer(
            TrainerState(
                global_step=3,
                log_history=[{"loss": 1.2, "grad_norm": 0.4, "step": 3}],
            )
        ),
    ]

    def build_or_raise(*arguments: object) -> StateOnlyTrainer:
        build_result = build_results.pop(0)
        if isinstance(build_result, RuntimeError):
            raise build_result
        return build_result

    monkeypatch.setattr(optimizer_comparison, "build_sft_trainer", build_or_raise)
    monkeypatch.setattr(optimizer_comparison, "run_trainer", sft_training.run_trainer)

    comparison = run_comparison(comparison_inputs)

    build_oom_result, passed_result = comparison["experiments"]
    assert (build_oom_result["outcome"], build_oom_result["failure_stage"]) == (
        "oom",
        "training",
    )
    assert build_oom_result["global_step"] == 0
    assert (passed_result["outcome"], passed_result["global_step"]) == ("passed", 3)
    assert comparison["failed_optimizers"] == []
    assert fake_comparison.released_sessions == 2


def test_run_optimizer_comparison_fails_experiment_that_misses_comparison_steps(
    fake_comparison: FakeComparisonCalls,
    comparison_inputs: ComparisonInputs,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    short_trainer = StateOnlyTrainer(
        TrainerState(global_step=2, log_history=[{"loss": 1.2, "step": 2}])
    )

    def build_short_trainer(*arguments: object) -> StateOnlyTrainer:
        return short_trainer

    monkeypatch.setattr(optimizer_comparison, "build_sft_trainer", build_short_trainer)
    monkeypatch.setattr(optimizer_comparison, "run_trainer", sft_training.run_trainer)
    single_settings = dataclasses.replace(
        comparison_inputs.settings, comparison_optimizers=("adamw_torch",)
    )

    comparison = run_comparison(comparison_inputs, single_settings)

    result = comparison["experiments"][0]
    run_manifest = read_run_manifest(Path(result["run_dir"]) / "run_manifest.json")
    assert (result["outcome"], result["failure_stage"]) == ("failed", "training")
    assert result["error_summary"] == "step_shortfall: global_step 2 < 기대 3"
    assert run_manifest["status"] == "failed"
    assert comparison["failed_optimizers"] == ["adamw_torch"]


def test_run_optimizer_comparison_records_training_error_and_runs_next_optimizer(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    fake_colab_secrets: dict[str, str],
    fake_comparison: FakeComparisonCalls,
    comparison_inputs: ComparisonInputs,
) -> None:
    fake_colab_secrets["WANDB_API_KEY"] = WANDB_KEY
    fake_wandb = FakeWandbModule()
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb.build_module())
    wandb_settings = dataclasses.replace(comparison_inputs.settings, report_to="wandb")
    fake_comparison.trainer_outcomes = [
        build_raised_error_outcome(f"wandb callback rejected {WANDB_KEY}"),
        build_outcome("passed", 3),
    ]

    with caplog.at_level(logging.WARNING):
        comparison = run_comparison(comparison_inputs, wandb_settings)

    failed_result, passed_result = comparison["experiments"]
    failed_manifest = read_run_manifest(
        Path(failed_result["run_dir"]) / "run_manifest.json"
    )
    assert (failed_result["outcome"], failed_result["failure_stage"]) == (
        "failed",
        "unexpected_error",
    )
    assert failed_result["error_summary"] == ("ValueError: wandb callback rejected ***")
    assert failed_result["wandb"]["status"] == "passed"
    assert [run.exit_codes for run in fake_wandb.started_runs] == [[1], [0]]
    assert (failed_manifest["status"], failed_manifest["failure_stage"]) == (
        "failed",
        "unexpected_error",
    )
    assert passed_result["outcome"] == "passed"
    assert comparison["failed_optimizers"] == ["adamw_torch"]
    assert fake_comparison.released_sessions == 2
    assert (
        "action=optimizer_experiment optimizer=adamw_torch error=ValueError"
        in caplog.text
    )
    assert WANDB_KEY not in read_output_texts(wandb_settings.output_root)
    assert WANDB_KEY not in caplog.text


def test_run_optimizer_comparison_records_load_error_and_runs_next_optimizer(
    monkeypatch: pytest.MonkeyPatch,
    fake_comparison: FakeComparisonCalls,
    comparison_inputs: ComparisonInputs,
    tiny_lora_model_factory: Callable[[], PeftModel],
) -> None:
    load_results: list[OSError | TrainingSession] = [
        OSError("disk quota exceeded"),
        build_stub_session(tiny_lora_model_factory()),
    ]

    def load_or_raise(
        settings: SftRunSettings,
        profile: TrainProfile,
        tokenizer: PreTrainedTokenizerBase,
        training_max_length: int,
    ) -> TrainingSession:
        load_result = load_results.pop(0)
        if isinstance(load_result, OSError):
            raise load_result
        return load_result

    monkeypatch.setattr(smoke_pipeline, "load_training_session", load_or_raise)
    fake_comparison.trainer_outcomes = [build_outcome("passed", 3)]

    comparison = run_comparison(comparison_inputs)

    failed_result, passed_result = comparison["experiments"]
    assert failed_result["error_summary"] == "OSError: disk quota exceeded"
    assert failed_result["wandb"]["status"] == "not_run"
    assert passed_result["outcome"] == "passed"
    assert comparison["failed_optimizers"] == ["adamw_torch"]


def test_run_optimizer_comparison_trains_without_wandb_when_key_is_missing(
    caplog: pytest.LogCaptureFixture,
    fake_colab_secrets: dict[str, str],
    fake_comparison: FakeComparisonCalls,
    comparison_inputs: ComparisonInputs,
) -> None:
    wandb_settings = dataclasses.replace(
        comparison_inputs.settings,
        report_to="wandb",
        comparison_optimizers=("adamw_torch",),
    )
    fake_comparison.trainer_outcomes = [build_outcome("passed", 3)]

    with caplog.at_level(logging.WARNING):
        comparison = run_comparison(comparison_inputs, wandb_settings)

    result = comparison["experiments"][0]
    assert (result["outcome"], result["wandb"]["status"]) == ("passed", "not_run")
    assert fake_comparison.trainers[0].trainer_options.report_to == "none"
    assert "action=wandb_api_key_read error=WandbApiKeyReadError" in caplog.text


def test_run_optimizer_comparison_rejects_smoke_data_after_switching_to_final(
    tmp_path: Path,
    fake_comparison: FakeComparisonCalls,
    comparison_inputs: ComparisonInputs,
    tiny_lora_model_factory: Callable[[], PeftModel],
) -> None:
    attempt_session = build_stub_session(tiny_lora_model_factory())
    attempt_result = ProfileAttemptResult(
        "passed",
        build_run_paths(
            Path(comparison_inputs.settings.output_root) / "passed-run",
            comparison_inputs.settings.output_root,
        ),
        attempt_session,
        "passed",
        build_train_profile(comparison_inputs.settings),
    )
    final_settings = dataclasses.replace(
        comparison_inputs.settings,
        training_stage="final",
        index_chunks_path=str(tmp_path / "없는색인.json"),
    )

    with pytest.raises(PreparedDataMismatchError, match="training_stage"):
        run_comparison(comparison_inputs, final_settings, attempt_result)

    assert fake_comparison.loads == []
    assert attempt_session.model is not None
    assert not Path(comparison_inputs.settings.output_root).exists()
