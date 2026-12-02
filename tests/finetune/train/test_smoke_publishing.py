import dataclasses
import sys
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip("trl")

from kant4.finetune.train import answer_generation, smoke_publishing
from kant4.finetune.train.answer_generation import ReloadedGeneration
from kant4.finetune.train.manifests import read_run_manifest, update_run_manifest
from kant4.finetune.train.model_setup import (
    LoadedBaseModel,
    TrainingSession,
    WeightIdentity,
    summarize_trainable_parameters,
)
from kant4.finetune.train.settings import build_indexed_profile_choice
from kant4.finetune.train.smoke_pipeline import prepare_training_data, start_run
from kant4.finetune.train.smoke_publishing import (
    describe_reload_outcome,
    format_attempt_record,
    format_profile_config,
    is_hub_target_configured,
    judge_generation_status,
    publish_to_hub,
    read_trained_weight_identity,
    save_final_adapter,
    summarize_run,
    verify_hub_reload,
    verify_local_reload,
)

HUB_TOKEN = "hf_secret_value_for_test"
COMMIT_SHA = "b" * 40
TRAINED_IDENTITY = WeightIdentity("Qwen/Qwen3-14B", None)
QUANTIZATION_STUB = {
    "load_in_4bit": False,
    "quant_type": None,
    "compute_dtype": None,
    "double_quant": None,
    "linear_4bit_module_count": 0,
}


def build_generation(answer_text, skip_reason=None):
    return {
        "record_id": "q1",
        "prompt_length": 10,
        "max_new_tokens": 16,
        "skip_reason": skip_reason,
        "generated_token_count": 3 if answer_text else 0,
        "stopped_by_end_token": True,
        "answer_text": answer_text,
    }


@pytest.fixture
def hub_settings(smoke_settings):
    return dataclasses.replace(
        smoke_settings, hub_repo_id="team/private-test", hub_branch="smoke"
    )


@pytest.fixture
def started_run(hub_settings, fake_tokenizer, session_report_stub):
    prepared = prepare_training_data(hub_settings, fake_tokenizer)
    run_paths = start_run(
        hub_settings,
        prepared,
        build_indexed_profile_choice(0, "최초 시도"),
        session_report_stub,
    )
    update_run_manifest(
        run_paths.run_manifest_path,
        {
            "weight_repo_id": TRAINED_IDENTITY.repo_id,
            "weight_revision": TRAINED_IDENTITY.revision,
        },
    )
    run_paths.final_adapter_dir.mkdir()
    for filename in (
        "adapter_model.safetensors",
        "adapter_config.json",
        "tokenizer_config.json",
    ):
        (run_paths.final_adapter_dir / filename).write_text("{}", encoding="utf-8")
    return prepared, run_paths


class FakeHfApi:
    def __init__(self, token, private=True, upload_error=None):
        self.token = token
        self.private = private
        self.upload_error = upload_error
        self.uploads = []

    def repo_info(self, repo_id):
        return SimpleNamespace(private=self.private)

    def list_repo_refs(self, repo_id):
        return SimpleNamespace(branches=[SimpleNamespace(name="main")])

    def create_branch(self, repo_id, *, branch, exist_ok):
        self.created_branch = branch

    def upload_folder(self, **upload_arguments):
        if self.upload_error is not None:
            raise self.upload_error
        self.uploads.append(upload_arguments)
        return SimpleNamespace(oid=COMMIT_SHA)


@pytest.fixture
def fake_hub(monkeypatch):
    hub_state = {"api_options": {}, "apis": []}

    def build_fake_api(token):
        fake_api = FakeHfApi(token, **hub_state["api_options"])
        hub_state["apis"].append(fake_api)
        return fake_api

    monkeypatch.setattr(smoke_publishing, "HfApi", build_fake_api)
    monkeypatch.setattr(
        smoke_publishing, "read_hub_token", lambda secret_name: HUB_TOKEN
    )
    monkeypatch.setattr(smoke_publishing, "configure_hub_timeout", lambda seconds: None)
    return hub_state


def test_is_hub_target_configured_requires_repo_and_branch(
    smoke_settings, hub_settings
):
    assert is_hub_target_configured(hub_settings) is True
    assert is_hub_target_configured(smoke_settings) is False
    assert (
        is_hub_target_configured(dataclasses.replace(hub_settings, hub_branch=" "))
        is False
    )


def test_describe_reload_outcome_reports_both_judgements():
    assert describe_reload_outcome("passed", "unverified") == (
        "어댑터 재로드·생성 성공 / 동일 기반 가중치 복원 미확인"
    )
    assert describe_reload_outcome("failed", "mismatch").endswith("불일치")


@pytest.mark.parametrize(
    ("generation", "expected"),
    [
        (build_generation("12.5% 증가"), "passed"),
        (build_generation(None, "출력 예산 부족"), "not_run"),
        (build_generation(""), "failed"),
    ],
)
def test_judge_generation_status_separates_skip_from_failure(generation, expected):
    assert judge_generation_status(generation) == expected


def test_publish_and_hub_cells_skip_without_target(smoke_settings):
    assert publish_to_hub(smoke_settings, None) is None
    assert verify_hub_reload(smoke_settings, None, None) is None


def test_publish_to_hub_records_commit_without_token(
    fake_hub, hub_settings, started_run
):
    _, run_paths = started_run

    commit_sha = publish_to_hub(hub_settings, run_paths)

    run_manifest = read_run_manifest(run_paths.run_manifest_path)
    upload_arguments = fake_hub["apis"][0].uploads[0]
    assert commit_sha == COMMIT_SHA
    assert (run_manifest["huggingface_commit_sha"], run_manifest["upload_status"]) == (
        COMMIT_SHA,
        "passed",
    )
    assert (upload_arguments["repo_id"], upload_arguments["revision"]) == (
        "team/private-test",
        "smoke",
    )
    assert fake_hub["apis"][0].created_branch == "smoke"
    assert HUB_TOKEN not in run_paths.run_manifest_path.read_text(encoding="utf-8")


def test_publish_to_hub_records_failure_stage_and_redacts_token(
    fake_hub, hub_settings, started_run
):
    _, run_paths = started_run
    fake_hub["api_options"] = {"upload_error": RuntimeError(f"denied for {HUB_TOKEN}")}

    with pytest.raises(RuntimeError):
        publish_to_hub(hub_settings, run_paths)

    run_manifest = read_run_manifest(run_paths.run_manifest_path)
    upload_check = run_manifest["pipeline_checks"]["hub_upload"]
    assert run_manifest["upload_status"] == "failed"
    assert upload_check["detail"]["failure_stage"] == "upload"
    assert HUB_TOKEN not in run_paths.run_manifest_path.read_text(encoding="utf-8")


def test_publish_to_hub_refuses_public_repository(fake_hub, hub_settings, started_run):
    _, run_paths = started_run
    fake_hub["api_options"] = {"private": False}

    with pytest.raises(ValueError, match="비공개 저장소가 아니다"):
        publish_to_hub(hub_settings, run_paths)

    detail = read_run_manifest(run_paths.run_manifest_path)["pipeline_checks"][
        "hub_upload"
    ]
    assert detail["detail"]["failure_stage"] == "verify_target"


def test_verify_hub_reload_records_reload_and_restore_separately(
    monkeypatch, fake_hub, hub_settings, started_run, capsys
):
    prepared, run_paths = started_run
    update_run_manifest(
        run_paths.run_manifest_path,
        {"huggingface_commit_sha": COMMIT_SHA, "upload_status": "passed"},
    )
    download_calls = []
    monkeypatch.setattr(
        smoke_publishing,
        "download_model_snapshot",
        lambda *arguments: download_calls.append(arguments) or "downloaded",
    )
    monkeypatch.setattr(
        smoke_publishing,
        "generate_with_saved_adapter",
        lambda settings, adapter_dir, record: ReloadedGeneration(
            WeightIdentity("Qwen/Qwen3-14B", None), build_generation("12.5% 증가")
        ),
    )
    monkeypatch.setattr(smoke_publishing, "release_gpu_memory", dict)

    reload_result = verify_hub_reload(hub_settings, run_paths, prepared)

    run_manifest = read_run_manifest(run_paths.run_manifest_path)
    assert download_calls[0][:3] == ("team/private-test", COMMIT_SHA, HUB_TOKEN)
    assert (
        run_manifest["hub_reload_status"],
        run_manifest["base_weights_restore_status"],
    ) == (
        "passed",
        "unverified",
    )
    assert run_manifest["restored_weight_repo_id"] == "Qwen/Qwen3-14B"
    assert (
        reload_result.summary_line
        == "어댑터 재로드·생성 성공 / 동일 기반 가중치 복원 미확인"
    )
    assert HUB_TOKEN not in capsys.readouterr().out


def test_verify_hub_reload_requires_uploaded_commit(
    fake_hub, hub_settings, started_run
):
    prepared, run_paths = started_run

    with pytest.raises(ValueError, match="Hub 업로드 셀을 먼저"):
        verify_hub_reload(hub_settings, run_paths, prepared)


def test_summarize_run_lists_profiles_checks_and_hub_state(hub_settings, started_run):
    _, run_paths = started_run

    summary = summarize_run(hub_settings, run_paths)

    assert f"실행 폴더: {run_paths.run_dir}" in summary
    assert (
        "최초 설정: initial: 마이크로배치 8 × 누적 2 (유효 16), rank 64, alpha 64"
        in summary
    )
    assert "실제 L4 학습: 미수행" in summary
    assert "template_alignment: passed" in summary
    assert "Hub 검증: 미수행" in summary
    assert "어댑터 재로드·생성 미실행 / 동일 기반 가중치 복원 미실행" in summary


def test_format_helpers_render_profile_and_attempt(smoke_settings, started_run):
    _, run_paths = started_run
    run_manifest = read_run_manifest(run_paths.run_manifest_path)
    attempt = {
        "run_id": "run-1",
        "label": "initial",
        "profile": {
            "micro_batch_size": 8,
            "gradient_accumulation_steps": 2,
            "lora_rank": 64,
            "lora_alpha": 64,
        },
        "outcome": "oom",
        "failure_stage": "training",
        "peak_vram_gib": 21.5,
        "first_step_passed": False,
    }

    assert "토큰 상한 1024, nf4" in format_profile_config(run_manifest["actual_config"])
    assert "(8, 2, 64, 64) → oom stage=training peak=21.5 GiB" in format_attempt_record(
        attempt
    )
    assert read_trained_weight_identity(run_manifest) == TRAINED_IDENTITY


def test_save_and_local_reload_use_saved_adapter_and_tokenizer_on_cpu(
    monkeypatch,
    smoke_settings,
    tiny_chat_tokenizer,
    tiny_base_model_factory,
    tiny_lora_model_factory,
    session_report_stub,
):
    prepared = prepare_training_data(smoke_settings, tiny_chat_tokenizer)
    run_paths = start_run(
        smoke_settings,
        prepared,
        build_indexed_profile_choice(0, None),
        session_report_stub,
    )
    lora_model = tiny_lora_model_factory()
    session = TrainingSession(
        model=lora_model,
        weight_identity=TRAINED_IDENTITY,
        quantization_report=QUANTIZATION_STUB,
        trainable_report=summarize_trainable_parameters(lora_model),
    )
    fake_unsloth = ModuleType("unsloth")
    fake_unsloth.FastLanguageModel = SimpleNamespace(for_inference=lambda model: model)
    monkeypatch.setitem(sys.modules, "unsloth", fake_unsloth)
    monkeypatch.setattr(
        answer_generation,
        "load_quantized_base_model",
        lambda settings: LoadedBaseModel(
            model=tiny_base_model_factory(),
            loader_tokenizer=tiny_chat_tokenizer,
            weight_identity=TRAINED_IDENTITY,
            quantization_report=QUANTIZATION_STUB,
        ),
    )

    final_adapter_dir = save_final_adapter(session, tiny_chat_tokenizer, run_paths)
    generation = verify_local_reload(smoke_settings, run_paths, prepared)

    pipeline_checks = read_run_manifest(run_paths.run_manifest_path)["pipeline_checks"]
    assert final_adapter_dir == str(run_paths.final_adapter_dir)
    assert pipeline_checks["final_adapter_saved"]["status"] == "passed"
    assert 1 <= generation["generated_token_count"] <= smoke_settings.max_new_tokens
    assert pipeline_checks["local_reload_generation"]["detail"][
        "base_weights_restore_status"
    ] == ("unverified")
