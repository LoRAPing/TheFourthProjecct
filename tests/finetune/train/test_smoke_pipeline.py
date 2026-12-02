import dataclasses
import json
from types import SimpleNamespace

import pytest

trl = pytest.importorskip("trl")
transformers = pytest.importorskip("transformers")

from kant4.finetune.train import smoke_pipeline
from kant4.finetune.train.jsonl_source import compute_file_sha256
from kant4.finetune.train.manifests import (
    ResumeMismatchError,
    read_dataset_manifest,
    read_run_manifest,
)
from kant4.finetune.train.model_setup import TrainingSession, WeightIdentity
from kant4.finetune.train.oom_search import read_attempt_records
from kant4.finetune.train.settings import (
    TrainProfile,
    build_actual_config,
    build_indexed_profile_choice,
)
from kant4.finetune.train.smoke_pipeline import (
    build_attempt_log_path,
    build_custom_profile,
    build_data_checks,
    build_initial_run_manifest,
    build_run_paths,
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

QUANTIZATION_STUB = {
    "load_in_4bit": False,
    "quant_type": None,
    "compute_dtype": None,
    "double_quant": None,
    "linear_4bit_module_count": 0,
}
TRAINABLE_STUB = {
    "trainable_parameters": 1,
    "total_parameters": 2,
    "trainable_tensor_count": 1,
    "only_lora_trainable": True,
}


def build_stub_session(model) -> TrainingSession:
    return TrainingSession(
        model=model,
        weight_identity=WeightIdentity("Qwen/Qwen3-14B", "a" * 40),
        quantization_report=QUANTIZATION_STUB,
        trainable_report=TRAINABLE_STUB,
    )


def build_outcome(outcome, global_step, error_summary=None):
    return {
        "outcome": outcome,
        "global_step": global_step,
        "final_loss": 1.5 if global_step else None,
        "first_step_passed": global_step >= 1,
        "training_time_seconds": 0.5,
        "error_summary": error_summary,
    }


@pytest.fixture
def prepared(smoke_settings, fake_tokenizer):
    return prepare_training_data(smoke_settings, fake_tokenizer)


@pytest.fixture
def fake_training(monkeypatch):
    calls = {"loads": [], "trainer_outcomes": [], "releases": 0}
    monkeypatch.setattr(
        smoke_pipeline,
        "load_training_session",
        lambda settings, profile, tokenizer: (
            calls["loads"].append(profile) or build_stub_session(object())
        ),
    )
    monkeypatch.setattr(
        smoke_pipeline, "build_sft_trainer", lambda *arguments: SimpleNamespace()
    )
    monkeypatch.setattr(
        smoke_pipeline,
        "run_trainer",
        lambda trainer, checkpoint: calls["trainer_outcomes"].pop(0),
    )

    def release_with_ample_vram():
        calls["releases"] += 1
        return {"free_vram_gib": 22.0, "total_vram_gib": 22.5}

    monkeypatch.setattr(smoke_pipeline, "release_gpu_memory", release_with_ample_vram)
    return calls


def test_build_run_paths_and_attempt_log_follow_run_layout(tmp_path, smoke_settings):
    run_paths = build_run_paths(tmp_path / "run-1")

    assert (
        run_paths.dataset_manifest_path == tmp_path / "run-1" / "dataset_manifest.json"
    )
    assert run_paths.run_manifest_path == tmp_path / "run-1" / "run_manifest.json"
    assert run_paths.checkpoint_dir.name == "checkpoints"
    assert run_paths.final_adapter_dir.name == "final_adapter"
    assert run_paths.hub_download_dir.name == "hub_download"
    assert build_attempt_log_path(smoke_settings).name == "oom_attempts.json"


def test_build_custom_profile_and_check_status_helpers():
    assert build_custom_profile(None) is None
    assert build_custom_profile((8, 2, 32, 32)) == TrainProfile(8, 2, 32, 32)
    assert convert_passed_to_check_status(True) == "passed"
    assert convert_passed_to_check_status(False) == "failed"


def test_split_source_rows_keeps_valid_rows_and_reports_reasons(
    smoke_settings, smoke_dataset_path, fake_tokenizer
):
    source_rows = smoke_pipeline.read_jsonl_rows(smoke_dataset_path, {})

    prepared_rows, excluded_rows = split_source_rows(
        source_rows, fake_tokenizer, smoke_settings
    )

    assert len(prepared_rows) == 9
    assert [row["row_number"] for row in excluded_rows] == [5, 6, 7]
    assert [row["reason"].split(":")[0] for row in excluded_rows] == [
        "parse_error",
        "missing_fields",
        "token_limit",
    ]
    assert excluded_rows[2]["record_id"] == "too-long"


def test_prepare_training_data_orders_rows_and_builds_dataset_manifest(
    smoke_settings, smoke_dataset_path, prepared
):
    manifest = prepared.dataset_manifest

    assert (
        manifest["total_samples"],
        manifest["valid_samples"],
        manifest["excluded_samples"],
    ) == (
        12,
        9,
        3,
    )
    assert manifest["file_sha256"] == compute_file_sha256(smoke_dataset_path)
    assert prepared.selected_row_numbers[0] == 3
    assert sorted(prepared.selected_row_numbers) == [1, 2, 3, 8, 9, 10, 11, 12, 13]
    assert prepared.template_alignment["passed"] is True
    assert prepared.longest_example_length == len(
        prepared.ordered_rows[0].example.input_ids
    )
    assert prepared.end_of_turn_id == 2


def test_prepare_training_data_rejects_file_without_valid_rows(
    tmp_path, fake_tokenizer
):
    empty_dataset = tmp_path / "empty.jsonl"
    empty_dataset.write_text("{oops\n", encoding="utf-8")
    settings = smoke_pipeline.SftRunSettings(
        dataset_path=str(empty_dataset), dataset_type="curated"
    )

    with pytest.raises(ValueError, match="유효한 학습 행이 없다"):
        prepare_training_data(settings, fake_tokenizer)


def test_build_data_checks_marks_unmet_sample_and_length_thresholds(
    smoke_settings, prepared
):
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
    assert long_sample_detail["row_number"] == prepared.selected_row_numbers[0]


def test_build_initial_run_manifest_starts_pending_without_hub_results(
    tmp_path, smoke_settings, prepared, session_report_stub
):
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
    monkeypatch, smoke_settings, prepared, session_report_stub
):
    monkeypatch.setattr(smoke_pipeline, "build_run_id", lambda *arguments: "fixed-run")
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


def test_record_pipeline_check_adds_entry_without_dropping_others(
    smoke_settings, prepared, session_report_stub
):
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
def test_has_enough_free_vram_requires_ninety_percent(free_vram, expected):
    assert has_enough_free_vram(free_vram) is expected


def test_rebuild_profile_choice_reads_profile_from_actual_config(smoke_settings):
    choice = build_indexed_profile_choice(4, "rank 하향")

    assert rebuild_profile_choice(build_actual_config(smoke_settings, choice)) == choice


def test_run_profile_search_steps_down_after_training_oom(
    fake_training, fake_tokenizer, smoke_settings, prepared, session_report_stub
):
    fake_training["trainer_outcomes"] = [
        build_outcome("oom", 0, "OutOfMemoryError: CUDA out of memory"),
        build_outcome("passed", 2),
    ]

    result = run_profile_search(
        smoke_settings, fake_tokenizer, prepared, session_report_stub
    )

    attempts = read_attempt_records(build_attempt_log_path(smoke_settings))
    assert [
        (attempt["label"], attempt["outcome"], attempt["failure_stage"])
        for attempt in attempts
    ] == [
        ("initial", "oom", "training"),
        ("fallback-1", "passed", None),
    ]
    assert result.status == "passed"
    assert result.session is not None
    assert fake_training["loads"] == [
        TrainProfile(8, 2, 64, 64),
        TrainProfile(4, 4, 64, 64),
    ]
    assert fake_training["releases"] == 1
    failed_manifest = read_run_manifest(
        build_run_paths(
            smoke_settings.output_root + "/" + attempts[0]["run_id"]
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


def test_run_profile_search_records_model_load_oom(
    monkeypatch,
    fake_training,
    fake_tokenizer,
    smoke_settings,
    prepared,
    session_report_stub,
):
    load_results = [
        RuntimeError("CUDA out of memory while loading"),
        build_stub_session(object()),
    ]

    def load_or_raise(settings, profile, tokenizer):
        load_result = load_results.pop(0)
        if isinstance(load_result, Exception):
            raise load_result
        return load_result

    monkeypatch.setattr(smoke_pipeline, "load_training_session", load_or_raise)
    fake_training["trainer_outcomes"] = [build_outcome("passed", 2)]

    result = run_profile_search(
        smoke_settings, fake_tokenizer, prepared, session_report_stub
    )

    attempts = read_attempt_records(build_attempt_log_path(smoke_settings))
    assert [(attempt["outcome"], attempt["failure_stage"]) for attempt in attempts] == [
        ("oom", "model_load"),
        ("passed", None),
    ]
    assert attempts[0]["peak_vram_basis"].startswith(
        smoke_pipeline.ATTEMPT_PEAK_VRAM_BASIS
    )
    assert result.status == "passed"


def test_run_profile_search_asks_for_restart_when_vram_stays_used(
    monkeypatch,
    fake_training,
    fake_tokenizer,
    smoke_settings,
    prepared,
    session_report_stub,
):
    monkeypatch.setattr(
        smoke_pipeline,
        "release_gpu_memory",
        lambda: {"free_vram_gib": 10.0, "total_vram_gib": 22.5},
    )
    fake_training["trainer_outcomes"] = [build_outcome("oom", 0, "OutOfMemoryError: x")]

    result = run_profile_search(
        smoke_settings, fake_tokenizer, prepared, session_report_stub
    )

    assert result.status == "restart_required"
    assert "런타임을 다시 시작" in result.message
    assert len(read_attempt_records(build_attempt_log_path(smoke_settings))) == 1


def test_run_profile_search_stops_when_configured_profile_hits_oom(
    fake_training, fake_tokenizer, smoke_settings, prepared, session_report_stub
):
    fixed_settings = dataclasses.replace(smoke_settings, profile_index=2)
    fake_training["trainer_outcomes"] = [build_outcome("oom", 0, "OutOfMemoryError: x")]

    result = run_profile_search(
        fixed_settings, fake_tokenizer, prepared, session_report_stub
    )

    assert (result.status, result.session) == ("oom", None)
    assert fake_training["loads"] == [TrainProfile(2, 8, 64, 64)]


def test_run_profile_attempt_marks_manifest_failed_on_unexpected_error(
    monkeypatch,
    fake_training,
    fake_tokenizer,
    smoke_settings,
    prepared,
    session_report_stub,
):
    def raise_unexpected_error(trainer, checkpoint):
        raise ValueError("unexpected")

    monkeypatch.setattr(smoke_pipeline, "run_trainer", raise_unexpected_error)
    monkeypatch.setattr(smoke_pipeline, "build_run_id", lambda *arguments: "broken-run")

    with pytest.raises(ValueError, match="unexpected"):
        run_profile_attempt(
            smoke_settings,
            fake_tokenizer,
            prepared,
            session_report_stub,
            build_indexed_profile_choice(0, None),
        )

    run_manifest = read_run_manifest(
        build_run_paths(smoke_settings.output_root + "/broken-run").run_manifest_path
    )
    assert (run_manifest["status"], run_manifest["failure_stage"]) == (
        "failed",
        "unexpected_error",
    )


def test_resume_run_requires_passed_search_or_resume_dir(
    smoke_settings, fake_tokenizer, prepared, session_report_stub
):
    with pytest.raises(ValueError, match="재개할 실행이 없다"):
        resume_run(smoke_settings, fake_tokenizer, prepared, session_report_stub, None)


def test_smoke_flow_trains_stops_resumes_and_blocks_changed_selection_on_cpu(
    monkeypatch,
    smoke_settings,
    tiny_chat_tokenizer,
    tiny_lora_model_factory,
    session_report_stub,
):
    monkeypatch.setattr(
        trl.SFTTrainer, "compute_loss", transformers.Trainer.compute_loss
    )
    monkeypatch.setattr(
        smoke_pipeline,
        "load_training_session",
        lambda settings, profile, tokenizer: build_stub_session(
            tiny_lora_model_factory()
        ),
    )
    prepared_data = prepare_training_data(smoke_settings, tiny_chat_tokenizer)

    search_result = run_profile_search(
        smoke_settings, tiny_chat_tokenizer, prepared_data, session_report_stub
    )
    stopped_manifest = read_run_manifest(search_result.run_paths.run_manifest_path)
    resume_result = resume_run(
        smoke_settings,
        tiny_chat_tokenizer,
        prepared_data,
        session_report_stub,
        search_result,
    )
    rejection_check = verify_resume_rejection(prepared_data, resume_result.run_paths)

    assert search_result.status == "passed", search_result.message
    assert (stopped_manifest["status"], stopped_manifest["training_steps"]) == (
        "interrupted",
        2,
    )
    assert stopped_manifest["checkpoint_path"].endswith("checkpoint-2")
    for check_name in (
        "first_optimizer_step",
        "trainer_batch_preserved",
        "checkpoint_saved",
    ):
        assert stopped_manifest["pipeline_checks"][check_name]["status"] == "passed", (
            check_name
        )
    assert (resume_result.global_step, resume_result.reached_total_steps) == (3, True)
    completed_manifest = read_run_manifest(resume_result.run_paths.run_manifest_path)
    assert completed_manifest["status"] == "completed"
    assert (
        completed_manifest["pipeline_checks"]["final_checkpoint_saved"]["status"]
        == "passed"
    )
    assert rejection_check["passed"] is True

    reordered_settings = dataclasses.replace(
        smoke_settings,
        data_seed=smoke_settings.data_seed + 1,
        resume_run_dir=str(resume_result.run_paths.run_dir),
    )
    manifest_text_before = resume_result.run_paths.run_manifest_path.read_text(
        encoding="utf-8"
    )
    with pytest.raises(ResumeMismatchError, match="selected_row_numbers"):
        resume_run(
            reordered_settings,
            tiny_chat_tokenizer,
            prepare_training_data(reordered_settings, tiny_chat_tokenizer),
            session_report_stub,
            None,
        )
    manifest_text_after = resume_result.run_paths.run_manifest_path.read_text(
        encoding="utf-8"
    )
    assert manifest_text_after == manifest_text_before
    assert json.loads(manifest_text_after)["training_steps"] == 3
