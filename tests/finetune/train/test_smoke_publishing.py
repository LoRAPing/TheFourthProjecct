import dataclasses
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from peft import PeftModel
from transformers import PreTrainedTokenizerFast

from kant4.finetune.train import answer_generation, smoke_publishing
from kant4.finetune.train.answer_generation import (
    GenerationResult,
    ReloadedGeneration,
)
from kant4.finetune.train.errors import IncompleteRunExportError
from kant4.finetune.train.jsonl_source import QaRecord
from kant4.finetune.train.manifests import read_run_manifest, update_run_manifest
from kant4.finetune.train.model_setup import (
    LoadedBaseModel,
    TrainingSession,
    WeightIdentity,
    summarize_trainable_parameters,
)
from kant4.finetune.train.oom_search import AttemptRecord, build_search_key
from kant4.finetune.train.session_check import SessionReport
from kant4.finetune.train.settings import (
    SftRunSettings,
    build_indexed_profile_choice,
    build_profile_record,
)
from kant4.finetune.train.smoke_pipeline import (
    PreparedData,
    RunPaths,
    prepare_training_data,
    start_run,
)
from kant4.finetune.train.smoke_publishing import (
    describe_reload_outcome,
    format_attempt_record,
    format_profile_config,
    is_hub_target_configured,
    judge_generation_status,
    publish_to_hub,
    read_trained_weight_identity,
    require_completed_run,
    save_final_adapter,
    summarize_run,
    verify_hub_reload,
    verify_local_reload,
)
from tests.finetune.train.fakes import (
    FakeBranch,
    FakeCommit,
    FakeQwenTokenizer,
    FakeRepoInfo,
    FakeRepoRefs,
)
from tests.finetune.train.stack_builders import (
    QUANTIZATION_STUB,
    build_tiny_base_model,
)

HUB_TOKEN = "hf_secret_value_for_test"
COMMIT_SHA = "b" * 40
TRAINED_IDENTITY = WeightIdentity("Qwen/Qwen3-14B", None)


def mark_run_completed(settings: SftRunSettings, run_paths: RunPaths) -> None:
    update_run_manifest(
        run_paths.run_manifest_path,
        {"status": "completed", "training_steps": settings.total_steps},
    )


def build_generation(
    answer_text: str | None, skip_reason: str | None = None
) -> GenerationResult:
    return GenerationResult(
        record_id="q1",
        prompt_length=10,
        max_new_tokens=16,
        skip_reason=skip_reason,
        generated_token_count=3 if answer_text else 0,
        stopped_by_end_token=True,
        answer_text=answer_text,
    )


@pytest.fixture
def hub_settings(smoke_settings: SftRunSettings) -> SftRunSettings:
    return dataclasses.replace(
        smoke_settings, hub_repo_id="team/private-test", hub_branch="smoke"
    )


@pytest.fixture
def started_run(
    hub_settings: SftRunSettings,
    fake_tokenizer: FakeQwenTokenizer,
    session_report_stub: SessionReport,
) -> tuple[PreparedData, RunPaths]:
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
    mark_run_completed(hub_settings, run_paths)
    run_paths.final_adapter_dir.mkdir()
    for filename in (
        "adapter_model.safetensors",
        "adapter_config.json",
        "tokenizer_config.json",
    ):
        (run_paths.final_adapter_dir / filename).write_text("{}", encoding="utf-8")
    return prepared, run_paths


class FakeHfApi:
    def __init__(
        self, token: str, private: bool, upload_error: Exception | None
    ) -> None:
        self.token = token
        self.private = private
        self.upload_error = upload_error
        self.uploads: list[dict[str, object]] = []
        self.created_branch: str | None = None

    def repo_info(self, repo_id: str) -> FakeRepoInfo:
        return FakeRepoInfo(private=self.private)

    def list_repo_refs(self, repo_id: str) -> FakeRepoRefs:
        return FakeRepoRefs(branches=[FakeBranch(name="main")])

    def create_branch(self, repo_id: str, *, branch: str, exist_ok: bool) -> None:
        self.created_branch = branch

    def upload_folder(self, **upload_arguments: object) -> FakeCommit:
        if self.upload_error is not None:
            raise self.upload_error
        self.uploads.append(upload_arguments)
        return FakeCommit(oid=COMMIT_SHA)


@dataclass
class FakeHubState:
    private: bool = True
    upload_error: Exception | None = None
    apis: list[FakeHfApi] = field(default_factory=list[FakeHfApi])
    hub_timeouts: list[float] = field(default_factory=list[float])

    def build_api(self, token: str) -> FakeHfApi:
        fake_api = FakeHfApi(token, self.private, self.upload_error)
        self.apis.append(fake_api)
        return fake_api


def read_test_hub_token(secret_name: str) -> str:
    return HUB_TOKEN


@pytest.fixture
def fake_hub(monkeypatch: pytest.MonkeyPatch) -> FakeHubState:
    hub_state = FakeHubState()
    monkeypatch.setattr(smoke_publishing, "HfApi", hub_state.build_api)
    monkeypatch.setattr(smoke_publishing, "read_hub_token", read_test_hub_token)
    monkeypatch.setattr(
        smoke_publishing, "configure_hub_timeout", hub_state.hub_timeouts.append
    )
    return hub_state


def read_json_object_field(detail: object, field_name: str) -> object:
    assert isinstance(detail, dict)
    return detail[field_name]


def test_is_hub_target_configured_requires_repo_and_branch(
    smoke_settings: SftRunSettings, hub_settings: SftRunSettings
) -> None:
    assert is_hub_target_configured(hub_settings) is True
    assert is_hub_target_configured(smoke_settings) is False
    assert (
        is_hub_target_configured(dataclasses.replace(hub_settings, hub_branch=" "))
        is False
    )


def test_describe_reload_outcome_reports_both_judgements() -> None:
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
def test_judge_generation_status_separates_skip_from_failure(
    generation: GenerationResult, expected: str
) -> None:
    assert judge_generation_status(generation) == expected


def test_publish_and_hub_cells_skip_without_target(
    smoke_settings: SftRunSettings, started_run: tuple[PreparedData, RunPaths]
) -> None:
    prepared, run_paths = started_run

    assert publish_to_hub(smoke_settings, run_paths) is None
    assert verify_hub_reload(smoke_settings, run_paths, prepared) is None


def test_publish_to_hub_records_commit_without_token(
    fake_hub: FakeHubState,
    hub_settings: SftRunSettings,
    started_run: tuple[PreparedData, RunPaths],
) -> None:
    _, run_paths = started_run

    commit_sha = publish_to_hub(hub_settings, run_paths)

    run_manifest = read_run_manifest(run_paths.run_manifest_path)
    upload_arguments = fake_hub.apis[0].uploads[0]
    assert commit_sha == COMMIT_SHA
    assert (run_manifest["huggingface_commit_sha"], run_manifest["upload_status"]) == (
        COMMIT_SHA,
        "passed",
    )
    assert (upload_arguments["repo_id"], upload_arguments["revision"]) == (
        "team/private-test",
        "smoke",
    )
    assert fake_hub.apis[0].created_branch == "smoke"
    assert HUB_TOKEN not in run_paths.run_manifest_path.read_text(encoding="utf-8")


def test_publish_to_hub_records_failure_stage_and_redacts_token(
    fake_hub: FakeHubState,
    hub_settings: SftRunSettings,
    started_run: tuple[PreparedData, RunPaths],
) -> None:
    _, run_paths = started_run
    fake_hub.upload_error = RuntimeError(f"denied for {HUB_TOKEN}")

    with pytest.raises(RuntimeError):
        publish_to_hub(hub_settings, run_paths)

    run_manifest = read_run_manifest(run_paths.run_manifest_path)
    upload_check = run_manifest["pipeline_checks"]["hub_upload"]
    assert run_manifest["upload_status"] == "failed"
    assert read_json_object_field(upload_check["detail"], "failure_stage") == "upload"
    assert HUB_TOKEN not in run_paths.run_manifest_path.read_text(encoding="utf-8")


def test_publish_to_hub_refuses_public_repository(
    fake_hub: FakeHubState,
    hub_settings: SftRunSettings,
    started_run: tuple[PreparedData, RunPaths],
) -> None:
    _, run_paths = started_run
    fake_hub.private = False

    with pytest.raises(ValueError, match="비공개 저장소가 아니다"):
        publish_to_hub(hub_settings, run_paths)

    detail = read_run_manifest(run_paths.run_manifest_path)["pipeline_checks"][
        "hub_upload"
    ]
    assert read_json_object_field(detail["detail"], "failure_stage") == "verify_target"


def patch_hub_reload_steps_recording_downloads(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[object, ...]]:
    download_calls: list[tuple[object, ...]] = []

    def record_snapshot_download(*arguments: object) -> str:
        download_calls.append(arguments)
        return "downloaded"

    def generate_fixed_reload(
        settings: SftRunSettings, adapter_dir: str | Path, record: QaRecord
    ) -> ReloadedGeneration:
        return ReloadedGeneration(
            WeightIdentity("Qwen/Qwen3-14B", None), build_generation("12.5% 증가")
        )

    monkeypatch.setattr(
        smoke_publishing, "download_model_snapshot", record_snapshot_download
    )
    monkeypatch.setattr(
        smoke_publishing, "generate_with_saved_adapter", generate_fixed_reload
    )
    monkeypatch.setattr(smoke_publishing, "release_gpu_memory", dict)
    return download_calls


def test_verify_hub_reload_records_reload_and_restore_separately(
    monkeypatch: pytest.MonkeyPatch,
    fake_hub: FakeHubState,
    hub_settings: SftRunSettings,
    started_run: tuple[PreparedData, RunPaths],
    capsys: pytest.CaptureFixture[str],
) -> None:
    prepared, run_paths = started_run
    update_run_manifest(
        run_paths.run_manifest_path,
        {"huggingface_commit_sha": COMMIT_SHA, "upload_status": "passed"},
    )
    download_calls = patch_hub_reload_steps_recording_downloads(monkeypatch)

    reload_result = verify_hub_reload(hub_settings, run_paths, prepared)

    run_manifest = read_run_manifest(run_paths.run_manifest_path)
    assert reload_result is not None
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
    fake_hub: FakeHubState,
    hub_settings: SftRunSettings,
    started_run: tuple[PreparedData, RunPaths],
) -> None:
    prepared, run_paths = started_run

    with pytest.raises(ValueError, match="Hub 업로드 셀을 먼저"):
        verify_hub_reload(hub_settings, run_paths, prepared)


def test_summarize_run_lists_profiles_checks_and_hub_state(
    hub_settings: SftRunSettings, started_run: tuple[PreparedData, RunPaths]
) -> None:
    _, run_paths = started_run

    summary = summarize_run(hub_settings, run_paths)

    assert f"실행 폴더: {run_paths.run_dir}" in summary
    assert (
        "최초 설정: initial: 마이크로배치 8 \N{MULTIPLICATION SIGN} 누적 2 (유효 16), "
        "rank 64, alpha 64" in summary
    )
    assert "실제 L4 학습: 미수행" in summary
    assert "상한 초과 1건 포함" in summary
    assert "template_alignment: passed" in summary
    assert "Hub 검증: 미수행" in summary
    assert "어댑터 재로드·생성 미실행 / 동일 기반 가중치 복원 미실행" in summary


def test_format_helpers_render_profile_and_attempt(
    smoke_settings: SftRunSettings, started_run: tuple[PreparedData, RunPaths]
) -> None:
    _, run_paths = started_run
    run_manifest = read_run_manifest(run_paths.run_manifest_path)
    attempt = AttemptRecord(
        run_id="run-1",
        search_key=build_search_key(smoke_settings, "c" * 64, True),
        profile_index=0,
        profile=build_profile_record(build_indexed_profile_choice(0, None).profile),
        label="initial",
        reason=None,
        outcome="oom",
        failure_stage="training",
        peak_vram_gib=21.5,
        peak_vram_basis=None,
        first_step_passed=False,
        recorded_at="2026-12-02T03:00:00+00:00",
    )

    assert "토큰 상한 1024, 학습 최대 길이 1739, nf4" in format_profile_config(
        run_manifest["actual_config"]
    )
    assert "(8, 2, 64, 64) → oom stage=training peak=21.5 GiB" in format_attempt_record(
        attempt
    )
    assert read_trained_weight_identity(run_manifest) == TRAINED_IDENTITY


def patch_tiny_inference_loader_recording_models(
    monkeypatch: pytest.MonkeyPatch, tokenizer: PreTrainedTokenizerFast
) -> list[PeftModel]:
    def load_tiny_base_model(
        settings: SftRunSettings, max_seq_length: int
    ) -> LoadedBaseModel:
        return LoadedBaseModel(
            model=build_tiny_base_model(tokenizer),
            loader_tokenizer=tokenizer,
            weight_identity=TRAINED_IDENTITY,
            quantization_report=QUANTIZATION_STUB,
        )

    fake_unsloth = ModuleType("unsloth")
    inference_models: list[PeftModel] = []
    monkeypatch.setattr(
        fake_unsloth,
        "FastLanguageModel",
        SimpleNamespace(for_inference=inference_models.append),
        raising=False,
    )
    monkeypatch.setitem(sys.modules, "unsloth", fake_unsloth)
    monkeypatch.setattr(
        answer_generation, "load_quantized_base_model", load_tiny_base_model
    )
    return inference_models


def test_save_and_local_reload_use_saved_adapter_and_tokenizer_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
    smoke_settings: SftRunSettings,
    tiny_chat_tokenizer: PreTrainedTokenizerFast,
    tiny_lora_model_factory: Callable[[], PeftModel],
    session_report_stub: SessionReport,
) -> None:
    prepared = prepare_training_data(smoke_settings, tiny_chat_tokenizer)
    run_paths = start_run(
        smoke_settings,
        prepared,
        build_indexed_profile_choice(0, None),
        session_report_stub,
    )
    mark_run_completed(smoke_settings, run_paths)
    lora_model = tiny_lora_model_factory()
    session = TrainingSession(
        model=lora_model,
        weight_identity=TRAINED_IDENTITY,
        quantization_report=QUANTIZATION_STUB,
        trainable_report=summarize_trainable_parameters(lora_model),
    )

    inference_models = patch_tiny_inference_loader_recording_models(
        monkeypatch, tiny_chat_tokenizer
    )

    final_adapter_dir = save_final_adapter(session, tiny_chat_tokenizer, run_paths)
    generation = verify_local_reload(smoke_settings, run_paths, prepared)

    pipeline_checks = read_run_manifest(run_paths.run_manifest_path)["pipeline_checks"]
    reload_detail = pipeline_checks["local_reload_generation"]["detail"]
    assert final_adapter_dir == str(run_paths.final_adapter_dir)
    assert pipeline_checks["final_adapter_saved"]["status"] == "passed"
    assert 1 <= generation["generated_token_count"] <= smoke_settings.max_new_tokens
    assert len(inference_models) == 1
    assert (
        read_json_object_field(reload_detail, "base_weights_restore_status")
        == "unverified"
    )


@pytest.mark.parametrize(
    ("status", "training_steps"),
    [("failed", 2), ("interrupted", 2), ("completed", 2), ("running", None)],
)
def test_require_completed_run_rejects_unfinished_runs(
    started_run: tuple[PreparedData, RunPaths],
    status: str,
    training_steps: int | None,
) -> None:
    _, run_paths = started_run
    update_run_manifest(
        run_paths.run_manifest_path,
        {"status": status, "training_steps": training_steps},
    )

    with pytest.raises(IncompleteRunExportError, match=f"status={status}"):
        require_completed_run(run_paths, "최종 어댑터 저장")


def test_save_final_adapter_refuses_failed_resume_without_writing(
    smoke_settings: SftRunSettings,
    tiny_chat_tokenizer: PreTrainedTokenizerFast,
    tiny_lora_model_factory: Callable[[], PeftModel],
    session_report_stub: SessionReport,
) -> None:
    prepared = prepare_training_data(smoke_settings, tiny_chat_tokenizer)
    run_paths = start_run(
        smoke_settings,
        prepared,
        build_indexed_profile_choice(0, None),
        session_report_stub,
    )
    update_run_manifest(
        run_paths.run_manifest_path,
        {"status": "failed", "failure_stage": "resume", "training_steps": 2},
    )
    lora_model = tiny_lora_model_factory()
    session = TrainingSession(
        model=lora_model,
        weight_identity=TRAINED_IDENTITY,
        quantization_report=QUANTIZATION_STUB,
        trainable_report=summarize_trainable_parameters(lora_model),
    )

    with pytest.raises(IncompleteRunExportError, match="training_steps=2/3"):
        save_final_adapter(session, tiny_chat_tokenizer, run_paths)

    assert not run_paths.final_adapter_dir.exists()
    assert (
        "final_adapter_saved"
        not in read_run_manifest(run_paths.run_manifest_path)["pipeline_checks"]
    )


def test_publish_to_hub_refuses_failed_run_without_contacting_hub(
    fake_hub: FakeHubState,
    hub_settings: SftRunSettings,
    started_run: tuple[PreparedData, RunPaths],
) -> None:
    _, run_paths = started_run
    update_run_manifest(
        run_paths.run_manifest_path, {"status": "failed", "failure_stage": "resume"}
    )

    with pytest.raises(IncompleteRunExportError, match="Hub 업로드"):
        publish_to_hub(hub_settings, run_paths)

    run_manifest = read_run_manifest(run_paths.run_manifest_path)
    assert (fake_hub.apis, fake_hub.hub_timeouts) == ([], [])
    assert run_manifest["upload_status"] == "not_run"
