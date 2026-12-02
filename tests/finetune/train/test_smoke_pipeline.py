import dataclasses
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest
from peft import PeftModel
from transformers import (
    PreTrainedTokenizerBase,
    PreTrainedTokenizerFast,
    Trainer,
    TrainerState,
)
from trl.trainer.sft_trainer import SFTTrainer

from kant4.finetune.train import sft_training, smoke_pipeline
from kant4.finetune.train.jsonl_source import (
    JsonValue,
    compute_file_sha256,
    read_jsonl_rows,
)
from kant4.finetune.train.manifests import (
    ResumeMismatchError,
    RunManifest,
    read_dataset_manifest,
    read_run_manifest,
)
from kant4.finetune.train.model_setup import TrainingSession, WeightIdentity
from kant4.finetune.train.oom_search import (
    AttemptOutcome,
    AttemptRecord,
    append_attempt_record,
    build_search_key,
    read_attempt_records,
)
from kant4.finetune.train.session_check import FreeVramReport, SessionReport
from kant4.finetune.train.settings import (
    OOM_FALLBACK_PROFILES,
    SftRunSettings,
    TrainProfile,
    build_actual_config,
    build_indexed_profile_choice,
    build_profile_record,
)
from kant4.finetune.train.sft_training import (
    REQUIRED_CHECKPOINT_FILES,
    TrainingOutcome,
)
from kant4.finetune.train.smoke_pipeline import (
    PreparedData,
    ProfileSearchResult,
    build_attempt_log_path,
    build_custom_profile,
    build_data_checks,
    build_initial_run_manifest,
    build_run_paths,
    compute_first_segment_target_step,
    convert_passed_to_check_status,
    has_enough_free_vram,
    prepare_training_data,
    rebuild_profile_choice,
    record_pipeline_check,
    resume_run,
    run_profile_attempt,
    run_profile_search,
    split_source_rows,
    start_run,
    verify_resume_rejection,
)
from tests.finetune.train.conftest import SMOKE_CONTEXT_REPEATS, build_smoke_record
from tests.finetune.train.fakes import FakeQwenTokenizer
from tests.finetune.train.stack_builders import QUANTIZATION_STUB, TRAINABLE_STUB


@dataclass(frozen=True)
class SearchInputs:
    settings: SftRunSettings
    tokenizer: PreTrainedTokenizerFast
    prepared: PreparedData
    environment: SessionReport


@dataclass
class FakeTrainingCalls:
    loads: list[TrainProfile] = field(default_factory=list[TrainProfile])
    load_max_lengths: list[int] = field(default_factory=list[int])
    trainer_outcomes: list[TrainingOutcome] = field(
        default_factory=list[TrainingOutcome]
    )
    resume_checkpoints: list[str | None] = field(default_factory=list[str | None])
    releases: int = 0


@dataclass
class StateOnlyTrainer:
    state: TrainerState

    def train(self, resume_from_checkpoint: str | None = None) -> None:
        return None


def build_stub_session(model: PeftModel) -> TrainingSession:
    return TrainingSession(
        model=model,
        weight_identity=WeightIdentity("Qwen/Qwen3-14B", "a" * 40),
        quantization_report=QUANTIZATION_STUB,
        trainable_report=TRAINABLE_STUB,
    )


def build_outcome(
    outcome: AttemptOutcome, global_step: int, error_summary: str | None = None
) -> TrainingOutcome:
    return TrainingOutcome(
        outcome=outcome,
        global_step=global_step,
        final_loss=1.5 if global_step else None,
        first_step_passed=global_step >= 1,
        training_time_seconds=0.5,
        error_summary=error_summary,
    )


def run_search(
    search_inputs: SearchInputs, settings: SftRunSettings | None = None
) -> ProfileSearchResult:
    return run_profile_search(
        settings or search_inputs.settings,
        search_inputs.tokenizer,
        search_inputs.prepared,
        search_inputs.environment,
    )


def build_unused_trainer(*arguments: object) -> SimpleNamespace:
    return SimpleNamespace()


def write_checkpoint(
    run_paths: smoke_pipeline.RunPaths,
    step: int,
    filenames: tuple[str, ...] = REQUIRED_CHECKPOINT_FILES,
) -> Path:
    checkpoint_path = run_paths.checkpoint_dir / f"checkpoint-{step}"
    checkpoint_path.mkdir(parents=True)
    for filename in filenames:
        (checkpoint_path / filename).write_text("x", encoding="utf-8")
    return checkpoint_path


def run_passed_search_with_checkpoint(
    fake_training: FakeTrainingCalls, search_inputs: SearchInputs
) -> smoke_pipeline.RunPaths:
    fake_training.trainer_outcomes = [build_outcome("passed", 2)]
    search_result = run_search(search_inputs)
    assert search_result.run_paths is not None
    write_checkpoint(search_result.run_paths, 2)
    return search_result.run_paths


def resume_from_run_dir(
    search_inputs: SearchInputs, run_paths: smoke_pipeline.RunPaths
) -> smoke_pipeline.ResumeResult:
    return resume_run(
        dataclasses.replace(
            search_inputs.settings, resume_run_dir=str(run_paths.run_dir)
        ),
        search_inputs.tokenizer,
        search_inputs.prepared,
        search_inputs.environment,
        None,
    )


def write_alt_answer_dataset(tmp_path: Path) -> Path:
    records = [
        {
            **build_smoke_record(f"q{index}", repeat),
            "alt_answer": "전기 대비 99.9% 증가했다.",
        }
        for index, repeat in enumerate(SMOKE_CONTEXT_REPEATS, start=1)
    ]
    dataset_path = tmp_path / "with_alt_answer.jsonl"
    dataset_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    return dataset_path


def rebuild_search_inputs(
    search_inputs: SearchInputs, settings: SftRunSettings
) -> SearchInputs:
    return dataclasses.replace(
        search_inputs,
        settings=settings,
        prepared=prepare_training_data(settings, search_inputs.tokenizer),
    )


def summarize_batch_check(
    run_manifest: RunManifest,
) -> tuple[int, JsonValue, JsonValue]:
    batch_detail = run_manifest["pipeline_checks"]["trainer_batch_preserved"]["detail"]
    assert isinstance(batch_detail, dict)
    assert isinstance(batch_detail["rows"], list)
    return (
        len(batch_detail["rows"]),
        batch_detail["micro_batch_size"],
        batch_detail["failed_row_positions"],
    )


@pytest.fixture
def prepared(
    smoke_settings: SftRunSettings, fake_tokenizer: FakeQwenTokenizer
) -> PreparedData:
    return prepare_training_data(smoke_settings, fake_tokenizer)


@pytest.fixture
def search_inputs(
    smoke_settings: SftRunSettings,
    tiny_chat_tokenizer: PreTrainedTokenizerFast,
    prepared: PreparedData,
    session_report_stub: SessionReport,
) -> SearchInputs:
    return SearchInputs(
        settings=smoke_settings,
        tokenizer=tiny_chat_tokenizer,
        prepared=prepared,
        environment=session_report_stub,
    )


@pytest.fixture
def fake_training(
    monkeypatch: pytest.MonkeyPatch, tiny_lora_model_factory: Callable[[], PeftModel]
) -> FakeTrainingCalls:
    calls = FakeTrainingCalls()

    def load_stub_session(
        settings: SftRunSettings,
        profile: TrainProfile,
        tokenizer: PreTrainedTokenizerBase,
        training_max_length: int,
    ) -> TrainingSession:
        calls.loads.append(profile)
        calls.load_max_lengths.append(training_max_length)
        return build_stub_session(tiny_lora_model_factory())

    def pop_trainer_outcome(
        build_trainer: object, checkpoint: str | None, expected_global_step: int
    ) -> TrainingOutcome:
        calls.resume_checkpoints.append(checkpoint)
        return calls.trainer_outcomes.pop(0)

    def release_with_ample_vram() -> FreeVramReport:
        calls.releases += 1
        return FreeVramReport(free_vram_gib=22.0, total_vram_gib=22.5)

    monkeypatch.setattr(smoke_pipeline, "load_training_session", load_stub_session)
    monkeypatch.setattr(smoke_pipeline, "build_sft_trainer", build_unused_trainer)
    monkeypatch.setattr(smoke_pipeline, "run_trainer", pop_trainer_outcome)
    monkeypatch.setattr(smoke_pipeline, "release_gpu_memory", release_with_ample_vram)
    return calls


def test_build_run_paths_and_attempt_log_follow_run_layout(
    tmp_path: Path, smoke_settings: SftRunSettings
) -> None:
    run_paths = build_run_paths(tmp_path / "run-1")

    assert (
        run_paths.dataset_manifest_path == tmp_path / "run-1" / "dataset_manifest.json"
    )
    assert run_paths.run_manifest_path == tmp_path / "run-1" / "run_manifest.json"
    assert run_paths.checkpoint_dir.name == "checkpoints"
    assert run_paths.final_adapter_dir.name == "final_adapter"
    assert run_paths.hub_download_dir.name == "hub_download"
    assert build_attempt_log_path(smoke_settings).name == "oom_attempts.json"


def test_build_custom_profile_and_check_status_helpers() -> None:
    assert build_custom_profile(None) is None
    assert build_custom_profile((8, 2, 32, 32)) == TrainProfile(8, 2, 32, 32)
    assert convert_passed_to_check_status(True) == "passed"
    assert convert_passed_to_check_status(False) == "failed"


def test_split_source_rows_keeps_valid_rows_and_reports_reasons(
    smoke_settings: SftRunSettings,
    smoke_dataset_path: Path,
    fake_tokenizer: FakeQwenTokenizer,
) -> None:
    source_rows = read_jsonl_rows(smoke_dataset_path, {})

    prepared_rows, excluded_rows = split_source_rows(
        source_rows, fake_tokenizer, smoke_settings
    )

    assert len(prepared_rows) == 10
    assert [row["row_number"] for row in excluded_rows] == [5, 6]
    assert [row["reason"].split(":")[0] for row in excluded_rows] == [
        "parse_error",
        "missing_fields",
    ]


def test_prepare_training_data_orders_rows_and_builds_dataset_manifest(
    smoke_dataset_path: Path, prepared: PreparedData
) -> None:
    manifest = prepared.dataset_manifest

    assert (
        manifest["total_samples"],
        manifest["valid_samples"],
        manifest["excluded_samples"],
    ) == (
        12,
        10,
        2,
    )
    assert manifest["file_sha256"] == compute_file_sha256(smoke_dataset_path)
    assert prepared.selected_row_numbers[0] == 7
    assert sorted(prepared.selected_row_numbers) == [1, 2, 3, 7, 8, 9, 10, 11, 12, 13]
    assert prepared.template_alignment["passed"] is True
    assert prepared.longest_example_length == len(
        prepared.ordered_rows[0].example.input_ids
    )
    assert prepared.end_of_turn_id == 2


def test_prepare_training_data_includes_over_limit_rows_and_extends_max_length(
    smoke_settings: SftRunSettings, prepared: PreparedData
) -> None:
    manifest = prepared.dataset_manifest

    assert manifest["over_limit_included"] is True
    assert manifest["over_limit_rows"] == [
        {
            "row_number": 7,
            "record_id": "too-long",
            "token_count": prepared.longest_example_length,
        }
    ]
    assert prepared.longest_example_length > smoke_settings.max_total_tokens
    assert prepared.training_max_length == prepared.longest_example_length


def test_prepare_training_data_excludes_over_limit_rows_after_included_search_oom(
    smoke_settings: SftRunSettings,
    prepared: PreparedData,
    fake_tokenizer: FakeQwenTokenizer,
) -> None:
    write_oom_attempts(smoke_settings, prepared.file_sha256, True)

    excluded_prepared = prepare_training_data(smoke_settings, fake_tokenizer)

    manifest = excluded_prepared.dataset_manifest
    assert manifest["over_limit_included"] is False
    assert manifest["over_limit_rows"] == prepared.dataset_manifest["over_limit_rows"]
    assert (
        manifest["total_samples"],
        manifest["valid_samples"],
        manifest["excluded_samples"],
    ) == (12, 9, 3)
    assert [row["row_number"] for row in manifest["excluded_rows"]] == [5, 6, 7]
    assert manifest["excluded_rows"][2]["reason"] == (
        f"token_limit_after_oom: 합산 {prepared.longest_example_length} 토큰 "
        f"> 상한 {smoke_settings.max_total_tokens}"
    )
    assert 7 not in excluded_prepared.selected_row_numbers
    assert excluded_prepared.training_max_length == smoke_settings.max_total_tokens


def test_prepare_training_data_keeps_over_limit_rows_after_only_last_profile_oom(
    smoke_settings: SftRunSettings,
    prepared: PreparedData,
    fake_tokenizer: FakeQwenTokenizer,
) -> None:
    last_index = len(OOM_FALLBACK_PROFILES) - 1
    write_oom_attempts(
        smoke_settings,
        prepared.file_sha256,
        True,
        range(last_index, last_index + 1),
    )

    kept_prepared = prepare_training_data(smoke_settings, fake_tokenizer)

    assert kept_prepared.dataset_manifest["over_limit_included"] is True
    assert kept_prepared.selected_row_numbers == prepared.selected_row_numbers


def test_prepare_training_data_rejects_file_without_valid_rows(
    tmp_path: Path, fake_tokenizer: FakeQwenTokenizer
) -> None:
    empty_dataset = tmp_path / "empty.jsonl"
    empty_dataset.write_text("{oops\n", encoding="utf-8")
    settings = SftRunSettings(dataset_path=str(empty_dataset), dataset_type="curated")

    with pytest.raises(ValueError, match="유효한 학습 행이 없다"):
        prepare_training_data(settings, fake_tokenizer)


def test_build_data_checks_marks_unmet_sample_and_length_thresholds(
    smoke_settings: SftRunSettings, prepared: PreparedData
) -> None:
    strict_settings = dataclasses.replace(
        smoke_settings,
        min_valid_samples=prepared.dataset_manifest["valid_samples"] + 1,
        long_sample_min_tokens=prepared.longest_example_length + 1,
    )

    data_checks = build_data_checks(strict_settings, prepared)

    assert {
        check_name: check["status"] for check_name, check in data_checks.items()
    } == {
        "template_alignment": "passed",
        "valid_sample_count": "failed",
        "long_sample_in_first_batch": "failed",
    }
    long_sample_detail = data_checks["long_sample_in_first_batch"]["detail"]
    assert isinstance(long_sample_detail, dict)
    assert long_sample_detail["row_number"] == prepared.selected_row_numbers[0]


def test_build_initial_run_manifest_starts_pending_without_hub_results(
    tmp_path: Path,
    smoke_settings: SftRunSettings,
    prepared: PreparedData,
    session_report_stub: SessionReport,
) -> None:
    hub_settings = dataclasses.replace(
        smoke_settings, hub_repo_id="", hub_branch="smoke"
    )
    run_paths = build_run_paths(tmp_path / "run-7")

    run_manifest = build_initial_run_manifest(
        hub_settings,
        prepared,
        build_indexed_profile_choice(3, "하향"),
        run_paths,
        session_report_stub,
    )

    assert run_manifest["experiment_id"] == "run-7"
    assert run_manifest["dataset_manifest"] == str(run_paths.dataset_manifest_path)
    assert (run_manifest["status"], run_manifest["training_steps"]) == ("pending", None)
    assert run_manifest["requested_config"]["profile_label"] == "initial"
    assert run_manifest["actual_config"]["profile_label"] == "fallback-3"
    assert (
        run_manifest["huggingface_repo_id"],
        run_manifest["huggingface_branch"],
    ) == (
        None,
        "smoke",
    )
    assert {
        run_manifest["upload_status"],
        run_manifest["hub_reload_status"],
        run_manifest["base_weights_restore_status"],
    } == {"not_run"}
    assert run_manifest["environment"] == session_report_stub


def test_start_run_writes_both_manifests_and_refuses_existing_run_dir(
    monkeypatch: pytest.MonkeyPatch,
    smoke_settings: SftRunSettings,
    prepared: PreparedData,
    session_report_stub: SessionReport,
) -> None:
    monkeypatch.setattr(smoke_pipeline, "build_run_id", build_fixed_run_id)
    choice = build_indexed_profile_choice(1, "OOM 이후 하향")

    run_paths = start_run(smoke_settings, prepared, choice, session_report_stub)
    run_manifest = read_run_manifest(run_paths.run_manifest_path)

    assert (
        read_dataset_manifest(run_paths.dataset_manifest_path)
        == prepared.dataset_manifest
    )
    assert run_manifest["status"] == "pending"
    assert run_manifest["selected_row_numbers"] == prepared.selected_row_numbers
    assert run_manifest["requested_config"]["profile_label"] == "initial"
    assert run_manifest["actual_config"]["profile_label"] == "fallback-1"
    assert (
        run_manifest["pipeline_checks"]["long_sample_in_first_batch"]["status"]
        == "passed"
    )
    with pytest.raises(FileExistsError):
        start_run(smoke_settings, prepared, choice, session_report_stub)


def write_oom_attempts(
    settings: SftRunSettings,
    file_sha256: str,
    over_limit_included: bool,
    profile_indexes: range = range(len(OOM_FALLBACK_PROFILES)),
) -> None:
    for profile_index in profile_indexes:
        append_attempt_record(
            build_attempt_log_path(settings),
            AttemptRecord(
                run_id=f"run-{profile_index}",
                search_key=build_search_key(settings, file_sha256, over_limit_included),
                profile_index=profile_index,
                profile=build_profile_record(OOM_FALLBACK_PROFILES[profile_index]),
                label=f"fallback-{profile_index}",
                reason=None,
                outcome="oom",
                failure_stage="training",
                peak_vram_gib=None,
                peak_vram_basis=None,
                first_step_passed=False,
                recorded_at="2026-12-02T03:00:00+00:00",
            ),
        )


def build_fixed_run_id(*arguments: object) -> str:
    return "fixed-run"


def build_broken_run_id(*arguments: object) -> str:
    return "broken-run"


def test_record_pipeline_check_adds_entry_without_dropping_others(
    smoke_settings: SftRunSettings,
    prepared: PreparedData,
    session_report_stub: SessionReport,
) -> None:
    run_paths = start_run(
        smoke_settings,
        prepared,
        build_indexed_profile_choice(0, None),
        session_report_stub,
    )

    record_pipeline_check(
        run_paths.run_manifest_path, "extra", "unverified", {"note": "x"}
    )

    pipeline_checks = read_run_manifest(run_paths.run_manifest_path)["pipeline_checks"]
    assert pipeline_checks["extra"] == {"status": "unverified", "detail": {"note": "x"}}
    assert "template_alignment" in pipeline_checks


@pytest.mark.parametrize(
    ("free_vram", "expected"),
    [
        ({"free_vram_gib": 21.0, "total_vram_gib": 22.5}, True),
        ({"free_vram_gib": 15.0, "total_vram_gib": 22.5}, False),
        ({"free_vram_gib": None, "total_vram_gib": None}, True),
    ],
)
def test_has_enough_free_vram_requires_ninety_percent(
    free_vram: FreeVramReport, expected: bool
) -> None:
    assert has_enough_free_vram(free_vram) is expected


def test_rebuild_profile_choice_reads_profile_from_actual_config(
    smoke_settings: SftRunSettings,
) -> None:
    choice = build_indexed_profile_choice(4, "rank 하향")

    assert (
        rebuild_profile_choice(
            build_actual_config(smoke_settings, choice, smoke_settings.max_total_tokens)
        )
        == choice
    )


def test_run_profile_search_steps_down_after_training_oom(
    fake_training: FakeTrainingCalls, search_inputs: SearchInputs
) -> None:
    fake_training.trainer_outcomes = [
        build_outcome("oom", 0, "OutOfMemoryError: CUDA out of memory"),
        build_outcome("passed", 2),
    ]

    result = run_search(search_inputs)

    settings = search_inputs.settings
    attempts = read_attempt_records(build_attempt_log_path(settings))
    assert [
        (attempt["label"], attempt["outcome"], attempt["failure_stage"])
        for attempt in attempts
    ] == [
        ("initial", "oom", "training"),
        ("fallback-1", "passed", None),
    ]
    assert result.status == "passed"
    assert result.session is not None
    assert result.run_paths is not None
    assert fake_training.loads == [
        TrainProfile(8, 2, 64, 64),
        TrainProfile(4, 4, 64, 64),
    ]
    assert fake_training.releases == 1
    failed_manifest = read_run_manifest(
        build_run_paths(
            settings.output_root + "/" + attempts[0]["run_id"]
        ).run_manifest_path
    )
    passed_manifest = read_run_manifest(result.run_paths.run_manifest_path)
    assert (failed_manifest["status"], failed_manifest["failure_stage"]) == (
        "failed",
        "training",
    )
    assert passed_manifest["status"] == "interrupted"
    assert passed_manifest["weight_revision"] == "a" * 40
    assert (
        passed_manifest["pipeline_checks"]["first_optimizer_step"]["status"] == "passed"
    )
    assert (
        passed_manifest["pipeline_checks"]["trainer_batch_preserved"]["status"]
        == "failed"
    )


def test_run_profile_search_retries_without_over_limit_rows_after_all_profiles_oom(
    monkeypatch: pytest.MonkeyPatch,
    fake_training: FakeTrainingCalls,
    search_inputs: SearchInputs,
) -> None:
    run_numbers = iter(range(100))

    def build_numbered_run_id(*arguments: object) -> str:
        return f"run-{next(run_numbers)}"

    monkeypatch.setattr(smoke_pipeline, "build_run_id", build_numbered_run_id)
    profile_count = len(OOM_FALLBACK_PROFILES)
    fake_training.trainer_outcomes = [
        *[build_outcome("oom", 0, "OutOfMemoryError: x")] * profile_count,
        build_outcome("passed", 2),
    ]

    result = run_search(search_inputs)

    attempts = read_attempt_records(build_attempt_log_path(search_inputs.settings))
    assert [
        (attempt["search_key"]["over_limit_included"], attempt["profile_index"])
        for attempt in attempts
    ] == [*[(True, index) for index in range(profile_count)], (False, 0)]
    assert result.status == "passed"
    assert result.prepared.dataset_manifest["over_limit_included"] is False
    assert 7 not in result.prepared.selected_row_numbers
    assert "상한 초과 1행" in result.message
    assert fake_training.load_max_lengths == [
        *[search_inputs.prepared.training_max_length] * profile_count,
        search_inputs.settings.max_total_tokens,
    ]


def test_run_profile_search_reports_exhausted_without_over_limit_rows(
    fake_training: FakeTrainingCalls,
    search_inputs: SearchInputs,
    fake_tokenizer: FakeQwenTokenizer,
) -> None:
    roomy_settings = dataclasses.replace(search_inputs.settings, max_total_tokens=2048)
    roomy_inputs = dataclasses.replace(
        search_inputs,
        settings=roomy_settings,
        prepared=prepare_training_data(roomy_settings, fake_tokenizer),
    )
    fake_training.trainer_outcomes = [
        build_outcome("oom", 0, "OutOfMemoryError: x")
    ] * len(OOM_FALLBACK_PROFILES)

    result = run_search(roomy_inputs)

    assert roomy_inputs.prepared.dataset_manifest["over_limit_rows"] == []
    assert (result.status, result.run_paths) == ("exhausted", None)
    assert result.prepared is roomy_inputs.prepared
    assert len(fake_training.loads) == len(OOM_FALLBACK_PROFILES)


def test_run_profile_search_records_model_load_oom(
    monkeypatch: pytest.MonkeyPatch,
    fake_training: FakeTrainingCalls,
    search_inputs: SearchInputs,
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
    fake_training.trainer_outcomes = [build_outcome("passed", 2)]

    result = run_search(search_inputs)

    attempts = read_attempt_records(build_attempt_log_path(search_inputs.settings))
    peak_vram_basis = attempts[0]["peak_vram_basis"]
    assert [(attempt["outcome"], attempt["failure_stage"]) for attempt in attempts] == [
        ("oom", "model_load"),
        ("passed", None),
    ]
    assert peak_vram_basis is not None
    assert peak_vram_basis.startswith(smoke_pipeline.ATTEMPT_PEAK_VRAM_BASIS)
    assert result.status == "passed"


def test_run_profile_search_asks_for_restart_when_vram_stays_used(
    monkeypatch: pytest.MonkeyPatch,
    fake_training: FakeTrainingCalls,
    search_inputs: SearchInputs,
) -> None:
    def release_with_little_vram() -> FreeVramReport:
        return FreeVramReport(free_vram_gib=10.0, total_vram_gib=22.5)

    monkeypatch.setattr(smoke_pipeline, "release_gpu_memory", release_with_little_vram)
    fake_training.trainer_outcomes = [build_outcome("oom", 0, "OutOfMemoryError: x")]

    result = run_search(search_inputs)

    assert result.status == "restart_required"
    assert "런타임을 다시 시작" in result.message
    assert (
        len(read_attempt_records(build_attempt_log_path(search_inputs.settings))) == 1
    )


def test_run_profile_search_stops_when_configured_profile_hits_oom(
    fake_training: FakeTrainingCalls, search_inputs: SearchInputs
) -> None:
    fixed_settings = dataclasses.replace(search_inputs.settings, profile_index=2)
    fake_training.trainer_outcomes = [build_outcome("oom", 0, "OutOfMemoryError: x")]

    result = run_search(search_inputs, fixed_settings)

    assert (result.status, result.session) == ("oom", None)
    assert fake_training.loads == [TrainProfile(2, 8, 64, 64)]


def test_run_profile_attempt_marks_manifest_failed_on_unexpected_error(
    monkeypatch: pytest.MonkeyPatch,
    fake_training: FakeTrainingCalls,
    search_inputs: SearchInputs,
) -> None:
    def raise_unexpected_error(
        build_trainer: object, checkpoint: str | None, expected_global_step: int
    ) -> None:
        raise ValueError("unexpected")

    monkeypatch.setattr(smoke_pipeline, "run_trainer", raise_unexpected_error)
    monkeypatch.setattr(smoke_pipeline, "build_run_id", build_broken_run_id)

    with pytest.raises(ValueError, match="unexpected"):
        run_profile_attempt(
            search_inputs.settings,
            search_inputs.tokenizer,
            search_inputs.prepared,
            search_inputs.environment,
            build_indexed_profile_choice(0, None),
        )

    run_manifest = read_run_manifest(
        build_run_paths(
            search_inputs.settings.output_root + "/broken-run"
        ).run_manifest_path
    )
    assert (run_manifest["status"], run_manifest["failure_stage"]) == (
        "failed",
        "unexpected_error",
    )


def test_resume_run_requires_passed_search_or_resume_dir(
    search_inputs: SearchInputs,
) -> None:
    with pytest.raises(ValueError, match="재개할 실행이 없다"):
        resume_run(
            search_inputs.settings,
            search_inputs.tokenizer,
            search_inputs.prepared,
            search_inputs.environment,
            None,
        )


def assert_stopped_at_checkpoint_two_with_passed_checks(
    stopped_manifest: RunManifest,
) -> None:
    stopped_checkpoint_path = stopped_manifest["checkpoint_path"]
    assert (stopped_manifest["status"], stopped_manifest["training_steps"]) == (
        "interrupted",
        2,
    )
    assert stopped_checkpoint_path is not None
    assert stopped_checkpoint_path.endswith("checkpoint-2")
    for check_name in (
        "first_optimizer_step",
        "trainer_batch_preserved",
        "checkpoint_saved",
    ):
        assert stopped_manifest["pipeline_checks"][check_name]["status"] == "passed", (
            check_name
        )
    assert summarize_batch_check(stopped_manifest) == (8, 8, [])


def assert_reordered_resume_blocked_without_manifest_change(
    smoke_settings: SftRunSettings,
    tiny_chat_tokenizer: PreTrainedTokenizerFast,
    session_report_stub: SessionReport,
    completed_run_dir: Path,
) -> None:
    completed_manifest_path = build_run_paths(completed_run_dir).run_manifest_path
    reordered_settings = dataclasses.replace(
        smoke_settings,
        data_seed=smoke_settings.data_seed + 1,
        resume_run_dir=str(completed_run_dir),
    )
    manifest_text_before = completed_manifest_path.read_text(encoding="utf-8")
    with pytest.raises(ResumeMismatchError, match="selected_row_numbers"):
        resume_run(
            reordered_settings,
            tiny_chat_tokenizer,
            prepare_training_data(reordered_settings, tiny_chat_tokenizer),
            session_report_stub,
            None,
        )
    manifest_text_after = completed_manifest_path.read_text(encoding="utf-8")
    assert manifest_text_after == manifest_text_before
    assert json.loads(manifest_text_after)["training_steps"] == 3


def test_smoke_flow_trains_stops_resumes_and_blocks_changed_selection_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
    smoke_settings: SftRunSettings,
    tiny_chat_tokenizer: PreTrainedTokenizerFast,
    tiny_lora_model_factory: Callable[[], PeftModel],
    session_report_stub: SessionReport,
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
    prepared_data = prepare_training_data(smoke_settings, tiny_chat_tokenizer)

    search_result = run_profile_search(
        smoke_settings, tiny_chat_tokenizer, prepared_data, session_report_stub
    )
    assert search_result.status == "passed", search_result.message
    assert search_result.run_paths is not None
    stopped_manifest = read_run_manifest(search_result.run_paths.run_manifest_path)
    assert stopped_manifest["actual_config"]["training_max_length"] == (
        prepared_data.longest_example_length
    )
    assert prepared_data.longest_example_length > smoke_settings.max_total_tokens
    resume_result = resume_run(
        smoke_settings,
        tiny_chat_tokenizer,
        prepared_data,
        session_report_stub,
        search_result,
    )
    rejection_check = verify_resume_rejection(prepared_data, resume_result.run_paths)

    assert_stopped_at_checkpoint_two_with_passed_checks(stopped_manifest)
    assert (resume_result.global_step, resume_result.reached_total_steps) == (3, True)
    completed_manifest = read_run_manifest(resume_result.run_paths.run_manifest_path)
    assert completed_manifest["status"] == "completed"
    assert (
        completed_manifest["pipeline_checks"]["final_checkpoint_saved"]["status"]
        == "passed"
    )
    assert rejection_check["passed"] is True

    assert_reordered_resume_blocked_without_manifest_change(
        smoke_settings,
        tiny_chat_tokenizer,
        session_report_stub,
        resume_result.run_paths.run_dir,
    )


@pytest.mark.parametrize(
    ("stop_step", "total_steps", "expected_step"),
    [(2, 3, 2), (None, 3, 3), (5, 3, 3)],
)
def test_compute_first_segment_target_step_uses_stop_step_within_total(
    smoke_settings: SftRunSettings,
    stop_step: int | None,
    total_steps: int,
    expected_step: int,
) -> None:
    settings = dataclasses.replace(
        smoke_settings,
        stop_after_checkpoint_step=stop_step,
        total_steps=total_steps,
    )

    assert compute_first_segment_target_step(settings) == expected_step


def test_run_profile_search_steps_down_after_trainer_build_oom(
    monkeypatch: pytest.MonkeyPatch,
    fake_training: FakeTrainingCalls,
    search_inputs: SearchInputs,
) -> None:
    build_results: list[RuntimeError | StateOnlyTrainer] = [
        RuntimeError("CUDA out of memory while building trainer"),
        StateOnlyTrainer(
            TrainerState(global_step=2, log_history=[{"loss": 1.4, "step": 2}])
        ),
    ]

    def build_or_raise(*arguments: object) -> StateOnlyTrainer:
        build_result = build_results.pop(0)
        if isinstance(build_result, RuntimeError):
            raise build_result
        return build_result

    monkeypatch.setattr(smoke_pipeline, "build_sft_trainer", build_or_raise)
    monkeypatch.setattr(smoke_pipeline, "run_trainer", sft_training.run_trainer)

    result = run_search(search_inputs)

    attempts = read_attempt_records(build_attempt_log_path(search_inputs.settings))
    assert [(attempt["label"], attempt["outcome"]) for attempt in attempts] == [
        ("initial", "oom"),
        ("fallback-1", "passed"),
    ]
    assert result.status == "passed"


def test_run_profile_search_fails_when_first_segment_misses_stop_step(
    monkeypatch: pytest.MonkeyPatch,
    fake_training: FakeTrainingCalls,
    search_inputs: SearchInputs,
) -> None:
    short_trainer = StateOnlyTrainer(
        TrainerState(global_step=1, log_history=[{"loss": 1.4, "step": 1}])
    )

    def build_short_trainer(*arguments: object) -> StateOnlyTrainer:
        return short_trainer

    monkeypatch.setattr(smoke_pipeline, "build_sft_trainer", build_short_trainer)
    monkeypatch.setattr(smoke_pipeline, "run_trainer", sft_training.run_trainer)

    result = run_search(search_inputs)

    assert result.status == "failed"
    assert result.run_paths is not None
    run_manifest = read_run_manifest(result.run_paths.run_manifest_path)
    assert (run_manifest["status"], run_manifest["failure_stage"]) == (
        "failed",
        "training",
    )
    assert "step_shortfall" in result.message


def test_resume_run_rejects_changed_field_mapping_with_same_selection(
    tmp_path: Path,
    fake_training: FakeTrainingCalls,
    search_inputs: SearchInputs,
) -> None:
    original_settings = dataclasses.replace(
        search_inputs.settings, dataset_path=str(write_alt_answer_dataset(tmp_path))
    )
    original_inputs = rebuild_search_inputs(search_inputs, original_settings)
    run_paths = run_passed_search_with_checkpoint(fake_training, original_inputs)
    remapped_settings = dataclasses.replace(
        original_settings,
        field_mapping={
            "alt_answer": "reference_answer",
            "reference_answer": "unused_answer",
        },
    )
    remapped_inputs = rebuild_search_inputs(search_inputs, remapped_settings)
    manifest_text_before = run_paths.run_manifest_path.read_text(encoding="utf-8")

    with pytest.raises(ResumeMismatchError) as raised:
        resume_from_run_dir(remapped_inputs, run_paths)

    assert (
        remapped_inputs.prepared.selected_row_numbers
        == original_inputs.prepared.selected_row_numbers
    )
    assert (
        remapped_inputs.prepared.ordered_rows[0].record.reference_answer
        != original_inputs.prepared.ordered_rows[0].record.reference_answer
    )
    assert "field_mapping" in str(raised.value)
    assert "training_examples_sha256" in str(raised.value)
    assert "selected_row_numbers" not in str(raised.value)
    assert fake_training.resume_checkpoints == [None]
    assert run_paths.run_manifest_path.read_text(encoding="utf-8") == (
        manifest_text_before
    )


def test_resume_run_blocks_mismatched_base_weights_before_training(
    monkeypatch: pytest.MonkeyPatch,
    fake_training: FakeTrainingCalls,
    search_inputs: SearchInputs,
    tiny_lora_model_factory: Callable[[], PeftModel],
) -> None:
    run_paths = run_passed_search_with_checkpoint(fake_training, search_inputs)
    released_models: list[TrainingSession] = []

    def load_other_revision(
        settings: SftRunSettings,
        profile: TrainProfile,
        tokenizer: PreTrainedTokenizerBase,
        training_max_length: int,
    ) -> TrainingSession:
        session = build_stub_session(tiny_lora_model_factory())
        session.weight_identity = WeightIdentity("Qwen/Qwen3-14B", "b" * 40)
        released_models.append(session)
        return session

    monkeypatch.setattr(smoke_pipeline, "load_training_session", load_other_revision)
    manifest_text_before = run_paths.run_manifest_path.read_text(encoding="utf-8")

    with pytest.raises(ResumeMismatchError, match="기반 가중치"):
        resume_from_run_dir(search_inputs, run_paths)

    assert fake_training.resume_checkpoints == [None]
    assert released_models[0].model is None
    assert run_paths.run_manifest_path.read_text(encoding="utf-8") == (
        manifest_text_before
    )


def test_resume_run_allows_unverified_base_weights_and_records_them(
    monkeypatch: pytest.MonkeyPatch,
    fake_training: FakeTrainingCalls,
    search_inputs: SearchInputs,
    tiny_lora_model_factory: Callable[[], PeftModel],
) -> None:
    run_paths = run_passed_search_with_checkpoint(fake_training, search_inputs)

    def load_without_revision(
        settings: SftRunSettings,
        profile: TrainProfile,
        tokenizer: PreTrainedTokenizerBase,
        training_max_length: int,
    ) -> TrainingSession:
        session = build_stub_session(tiny_lora_model_factory())
        session.weight_identity = WeightIdentity("Qwen/Qwen3-14B", None)
        return session

    monkeypatch.setattr(smoke_pipeline, "load_training_session", load_without_revision)
    fake_training.trainer_outcomes = [build_outcome("passed", 3)]

    resume_result = resume_from_run_dir(search_inputs, run_paths)

    resume_detail = read_run_manifest(run_paths.run_manifest_path)["pipeline_checks"][
        "resume_global_step"
    ]["detail"]
    assert resume_result.reached_total_steps is True
    assert isinstance(resume_detail, dict)
    assert resume_detail["base_weights_match"] == "unverified"


def test_resume_run_uses_newest_complete_checkpoint_and_records_skipped(
    fake_training: FakeTrainingCalls, search_inputs: SearchInputs
) -> None:
    run_paths = run_passed_search_with_checkpoint(fake_training, search_inputs)
    incomplete_checkpoint = write_checkpoint(
        run_paths, 3, REQUIRED_CHECKPOINT_FILES[:2]
    )
    fake_training.trainer_outcomes = [build_outcome("passed", 3)]

    resume_from_run_dir(search_inputs, run_paths)

    resume_detail = read_run_manifest(run_paths.run_manifest_path)["pipeline_checks"][
        "resume_global_step"
    ]["detail"]
    complete_checkpoint = str(run_paths.checkpoint_dir / "checkpoint-2")
    assert fake_training.resume_checkpoints[-1] == complete_checkpoint
    assert isinstance(resume_detail, dict)
    assert resume_detail["resumed_from"] == complete_checkpoint
    assert resume_detail["skipped_incomplete_checkpoints"] == [
        str(incomplete_checkpoint)
    ]


def test_resume_run_reports_when_no_checkpoint_is_complete(
    fake_training: FakeTrainingCalls, search_inputs: SearchInputs
) -> None:
    fake_training.trainer_outcomes = [build_outcome("passed", 2)]
    search_result = run_search(search_inputs)
    assert search_result.run_paths is not None
    write_checkpoint(search_result.run_paths, 2, REQUIRED_CHECKPOINT_FILES[:1])

    with pytest.raises(FileNotFoundError, match="checkpoint-2"):
        resume_from_run_dir(search_inputs, search_result.run_paths)
