import dataclasses
import json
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
from kant4.finetune.train.hub_staging import HUB_UPLOAD_PATTERNS
from kant4.finetune.train.jsonl_source import JsonValue, QaRecord
from kant4.finetune.train.manifests import (
    PipelineCheck,
    read_run_manifest,
    update_run_manifest,
)
from kant4.finetune.train.model_setup import (
    LoadedBaseModel,
    TrainingSession,
    WeightIdentity,
    summarize_trainable_parameters,
)
from kant4.finetune.train.session_check import SessionReport
from kant4.finetune.train.settings import (
    SftRunSettings,
    build_train_profile,
)
from kant4.finetune.train.smoke_pipeline import (
    PreparedData,
    RunPaths,
    prepare_training_data,
    record_pipeline_check,
    start_run,
)
from kant4.finetune.train.smoke_publishing import (
    HubPublishResult,
    HubReloadResult,
    HubSkipped,
    IncompleteRunExportError,
    describe_hub_skip_reason,
    describe_reload_outcome,
    is_hub_target_configured,
    judge_generation_status,
    judge_rag_json_status,
    list_missing_hub_target_settings,
    publish_to_hub,
    read_trained_weight_identity,
    require_completed_run,
    save_final_adapter,
    verify_hub_reload,
    verify_local_reload,
)
from tests.finetune.train.conftest import SMOKE_RAG_ANSWER, SMOKE_SENTENCE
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
FINAL_ADAPTER_FILE_NAMES = (
    "adapter_model.safetensors",
    "adapter_config.json",
    "tokenizer_config.json",
)
PUBLISHED_FILE_NAMES = [
    *FINAL_ADAPTER_FILE_NAMES,
    "run_manifest.json",
    "dataset_manifest.json",
    "training_log.json",
]
CHECKPOINT_LOG_SOURCE = "checkpoints/checkpoint-3/trainer_state.json"
GENERATED_ANSWER_TEXT = "모델이 생성한 답변 문장"


def mark_run_completed(settings: SftRunSettings, run_paths: RunPaths) -> None:
    update_run_manifest(
        run_paths.run_manifest_path,
        {"status": "completed", "training_steps": settings.total_steps},
    )


def build_log_history(final_step: int) -> list[dict[str, JsonValue]]:
    return [
        {
            "step": step,
            "epoch": step / final_step,
            "loss": 2.0 / step,
            "grad_norm": 0.5,
            "learning_rate": 1e-4,
        }
        for step in range(1, final_step + 1)
    ]


def write_checkpoint_trainer_state(run_paths: RunPaths, final_step: int) -> Path:
    trainer_state_path = (
        run_paths.checkpoint_dir / f"checkpoint-{final_step}" / "trainer_state.json"
    )
    trainer_state_path.parent.mkdir(parents=True)
    trainer_state_path.write_text(
        json.dumps({"log_history": build_log_history(final_step)}), encoding="utf-8"
    )
    return trainer_state_path


def build_generation(
    answer_text: str | None,
    skip_reason: str | None = None,
    rag_json_valid: bool | None = None,
) -> GenerationResult:
    return GenerationResult(
        record_id="q1",
        prompt_length=10,
        max_new_tokens=16,
        skip_reason=skip_reason,
        generated_token_count=3 if answer_text else 0,
        stopped_by_end_token=True,
        answer_text=answer_text,
        rag_json_valid=rag_json_valid,
        rag_json_error="모델 출력이 형식을 어겼다" if rag_json_valid is False else None,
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
        build_train_profile(hub_settings),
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
    write_checkpoint_trainer_state(run_paths, hub_settings.total_steps)
    run_paths.final_adapter_dir.mkdir()
    for filename in FINAL_ADAPTER_FILE_NAMES:
        (run_paths.final_adapter_dir / filename).write_text("{}", encoding="utf-8")
    return prepared, run_paths


def read_folder_files(folder_path: object) -> dict[str, str]:
    assert isinstance(folder_path, str)
    return {
        file_path.name: file_path.read_text(encoding="utf-8")
        for file_path in Path(folder_path).iterdir()
    }


class FakeHfApi:
    def __init__(
        self, token: str, private: bool, upload_error: Exception | None
    ) -> None:
        self.token = token
        self.private = private
        self.upload_error = upload_error
        self.upload_calls = 0
        self.uploads: list[dict[str, object]] = []
        self.uploaded_files: list[dict[str, str]] = []
        self.created_branch: str | None = None

    def repo_info(self, repo_id: str) -> FakeRepoInfo:
        return FakeRepoInfo(private=self.private)

    def list_repo_refs(self, repo_id: str) -> FakeRepoRefs:
        return FakeRepoRefs(branches=[FakeBranch(name="main")])

    def create_branch(self, repo_id: str, *, branch: str, exist_ok: bool) -> None:
        self.created_branch = branch

    def upload_folder(self, **upload_arguments: object) -> FakeCommit:
        self.upload_calls += 1
        if self.upload_error is not None:
            raise self.upload_error
        self.uploads.append(upload_arguments)
        self.uploaded_files.append(read_folder_files(upload_arguments["folder_path"]))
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


@pytest.mark.parametrize(
    ("generation", "expected"),
    [
        (build_generation(SMOKE_RAG_ANSWER, rag_json_valid=True), "passed"),
        (build_generation("12.5% 증가", rag_json_valid=False), "failed"),
        (build_generation(None, "출력 예산 부족"), "not_run"),
    ],
)
def test_judge_rag_json_status_reads_validation_result(
    generation: GenerationResult, expected: str
) -> None:
    assert judge_rag_json_status(generation) == expected


def test_list_missing_hub_target_settings_names_blank_settings(
    smoke_settings: SftRunSettings, hub_settings: SftRunSettings
) -> None:
    assert list_missing_hub_target_settings(smoke_settings) == [
        "hub_repo_id",
        "hub_branch",
    ]
    assert list_missing_hub_target_settings(
        dataclasses.replace(hub_settings, hub_branch=" ")
    ) == ["hub_branch"]
    assert list_missing_hub_target_settings(hub_settings) == []


def test_publish_and_hub_cells_return_skip_reason_without_target(
    fake_hub: FakeHubState,
    smoke_settings: SftRunSettings,
    started_run: tuple[PreparedData, RunPaths],
) -> None:
    prepared, run_paths = started_run

    publish_outcome = publish_to_hub(smoke_settings, run_paths)
    reload_outcome = verify_hub_reload(smoke_settings, run_paths, prepared)

    assert isinstance(publish_outcome, HubSkipped)
    assert isinstance(reload_outcome, HubSkipped)
    assert publish_outcome.reason == describe_hub_skip_reason(
        smoke_settings, "Hub 게시"
    )
    assert "hub_repo_id·hub_branch" in publish_outcome.reason
    assert "Hub 재로드" in reload_outcome.reason
    assert (fake_hub.apis, fake_hub.hub_timeouts) == ([], [])


def collect_json_strings(value: JsonValue) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [
            text
            for key, item in value.items()
            for text in [key, *collect_json_strings(item)]
        ]
    if isinstance(value, list):
        return [text for item in value for text in collect_json_strings(item)]
    return []


def read_uploaded_json(fake_hub: FakeHubState, file_name: str) -> JsonValue:
    uploaded_value: JsonValue = json.loads(
        fake_hub.apis[0].uploaded_files[0][file_name]
    )
    return uploaded_value


def test_publish_to_hub_uploads_model_and_records_in_one_commit(
    fake_hub: FakeHubState,
    hub_settings: SftRunSettings,
    started_run: tuple[PreparedData, RunPaths],
) -> None:
    _, run_paths = started_run

    publish_outcome = publish_to_hub(hub_settings, run_paths)

    fake_api = fake_hub.apis[0]
    upload_arguments = fake_api.uploads[0]
    run_manifest = read_run_manifest(run_paths.run_manifest_path)
    published_run_manifest = read_uploaded_json(fake_hub, "run_manifest.json")
    assert publish_outcome == HubPublishResult(
        COMMIT_SHA, PUBLISHED_FILE_NAMES, CHECKPOINT_LOG_SOURCE
    )
    assert fake_api.upload_calls == 1
    assert sorted(fake_api.uploaded_files[0]) == sorted(PUBLISHED_FILE_NAMES)
    assert upload_arguments["allow_patterns"] == list(HUB_UPLOAD_PATTERNS)
    assert (upload_arguments["repo_id"], upload_arguments["revision"]) == (
        "team/private-test",
        "smoke",
    )
    assert not Path(str(upload_arguments["folder_path"])).exists()
    assert fake_api.created_branch == "smoke"
    assert (run_manifest["huggingface_commit_sha"], run_manifest["upload_status"]) == (
        COMMIT_SHA,
        "passed",
    )
    assert read_json_object_field(published_run_manifest, "huggingface_commit_sha") is (
        None
    )
    assert run_manifest["pipeline_checks"]["hub_upload"]["detail"] == {
        "branch_created": True,
        "commit_sha": COMMIT_SHA,
        "published_files": PUBLISHED_FILE_NAMES,
        "training_log_source": CHECKPOINT_LOG_SOURCE,
    }


def test_publish_to_hub_uploads_training_log_from_final_checkpoint(
    fake_hub: FakeHubState,
    hub_settings: SftRunSettings,
    started_run: tuple[PreparedData, RunPaths],
) -> None:
    _, run_paths = started_run

    publish_to_hub(hub_settings, run_paths)

    training_log = read_uploaded_json(fake_hub, "training_log.json")
    entries = read_json_object_field(training_log, "entries")
    assert read_json_object_field(training_log, "source") == CHECKPOINT_LOG_SOURCE
    assert read_json_object_field(training_log, "final_step") == 3
    assert isinstance(entries, list)
    assert entries[-1] == {
        "step": 3,
        "epoch": 1.0,
        "loss": 2.0 / 3,
        "grad_norm": 0.5,
        "learning_rate": 1e-4,
    }
    assert [read_json_object_field(entry, "step") for entry in entries] == [1, 2, 3]


def test_publish_to_hub_falls_back_to_trainer_end_log_without_checkpoint_state(
    fake_hub: FakeHubState,
    hub_settings: SftRunSettings,
    started_run: tuple[PreparedData, RunPaths],
) -> None:
    _, run_paths = started_run
    (run_paths.checkpoint_dir / "checkpoint-3" / "trainer_state.json").unlink()
    run_paths.trainer_end_log_path.write_text(
        json.dumps(build_log_history(3)), encoding="utf-8"
    )

    publish_outcome = publish_to_hub(hub_settings, run_paths)

    training_log = read_uploaded_json(fake_hub, "training_log.json")
    assert isinstance(publish_outcome, HubPublishResult)
    assert publish_outcome.training_log_source == "trainer.state.log_history (학습 끝)"
    assert read_json_object_field(training_log, "source") == (
        publish_outcome.training_log_source
    )


def test_publish_to_hub_uploads_records_without_text_paths_or_token(
    fake_hub: FakeHubState,
    hub_settings: SftRunSettings,
    started_run: tuple[PreparedData, RunPaths],
    tmp_path: Path,
) -> None:
    _, run_paths = started_run
    record_pipeline_check(
        run_paths.run_manifest_path,
        "local_reload_generation",
        "passed",
        {"prompt_length": 10, "answer_text": GENERATED_ANSWER_TEXT, "input_ids": [7]},
    )
    forbidden_texts = (
        str(tmp_path),
        tmp_path.as_posix(),
        HUB_TOKEN,
        SMOKE_SENTENCE.strip(),
        "당기 매출액 증가율은?",
        GENERATED_ANSWER_TEXT,
        "answer_text",
        "input_ids",
    )

    publish_to_hub(hub_settings, run_paths)

    published_texts = [
        text
        for file_name in ("run_manifest.json", "dataset_manifest.json")
        for text in collect_json_strings(read_uploaded_json(fake_hub, file_name))
    ]
    published_checks = read_json_object_field(
        read_uploaded_json(fake_hub, "run_manifest.json"), "pipeline_checks"
    )
    published_dataset = read_uploaded_json(fake_hub, "dataset_manifest.json")
    assert [
        text
        for text in published_texts
        if any(forbidden_text in text for forbidden_text in forbidden_texts)
    ] == []
    assert read_json_object_field(published_checks, "local_reload_generation") == {
        "status": "passed",
        "detail": {"prompt_length": 10},
    }
    assert read_json_object_field(published_dataset, "source_file_name") == (
        "raw_test.jsonl"
    )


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
    assert run_manifest["huggingface_commit_sha"] is None
    assert fake_hub.apis[0].upload_calls == 1
    assert read_json_object_field(upload_check["detail"], "failure_stage") == "upload"
    assert "***" in str(read_json_object_field(upload_check["detail"], "error"))
    assert HUB_TOKEN not in run_paths.run_manifest_path.read_text(encoding="utf-8")


def test_publish_to_hub_records_staging_failure_before_contacting_hub(
    fake_hub: FakeHubState,
    hub_settings: SftRunSettings,
    started_run: tuple[PreparedData, RunPaths],
) -> None:
    _, run_paths = started_run
    (run_paths.checkpoint_dir / "checkpoint-3" / "trainer_state.json").unlink()

    with pytest.raises(ValueError, match="step 3 까지의 로그가 없다"):
        publish_to_hub(hub_settings, run_paths)

    run_manifest = read_run_manifest(run_paths.run_manifest_path)
    upload_check = run_manifest["pipeline_checks"]["hub_upload"]
    assert fake_hub.apis == []
    assert run_manifest["upload_status"] == "failed"
    assert read_json_object_field(upload_check["detail"], "failure_stage") == (
        "stage_files"
    )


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
    assert fake_hub.apis[0].upload_calls == 0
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
            WeightIdentity("Qwen/Qwen3-14B", None),
            build_generation(SMOKE_RAG_ANSWER, rag_json_valid=True),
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
    assert isinstance(reload_result, HubReloadResult)
    assert download_calls[0][:3] == ("team/private-test", COMMIT_SHA, HUB_TOKEN)
    assert (
        run_manifest["hub_reload_status"],
        run_manifest["base_weights_restore_status"],
    ) == (
        "passed",
        "unverified",
    )
    assert run_manifest["restored_weight_repo_id"] == "Qwen/Qwen3-14B"
    hub_generation_check = run_manifest["pipeline_checks"]["hub_reload_generation"]
    assert hub_generation_check["status"] == "passed"
    assert (
        read_json_object_field(hub_generation_check["detail"], "answer_text")
        == SMOKE_RAG_ANSWER
    )
    assert (
        read_json_object_field(hub_generation_check["detail"], "rag_json_valid") is True
    )
    assert run_manifest["pipeline_checks"]["hub_reload_rag_json"] == {
        "status": "passed",
        "detail": {"commit_sha": COMMIT_SHA, "rag_json_error": None},
    }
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


def test_read_trained_weight_identity_reads_run_manifest(
    started_run: tuple[PreparedData, RunPaths],
) -> None:
    _, run_paths = started_run
    run_manifest = read_run_manifest(run_paths.run_manifest_path)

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


def assert_local_reload_records_invalid_rag_json(
    pipeline_checks: dict[str, PipelineCheck], generation: GenerationResult
) -> None:
    reload_check = pipeline_checks["local_reload_generation"]
    rag_json_check = pipeline_checks["local_reload_rag_json"]
    assert reload_check["status"] == (
        "passed" if generation["answer_text"] else "failed"
    )
    assert (
        read_json_object_field(reload_check["detail"], "answer_text")
        == generation["answer_text"]
    )
    assert read_json_object_field(reload_check["detail"], "rag_json_valid") is False
    assert generation["rag_json_valid"] is False
    assert rag_json_check["status"] == "failed"
    assert (
        read_json_object_field(rag_json_check["detail"], "rag_json_error")
        == generation["rag_json_error"]
    )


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
        build_train_profile(smoke_settings),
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
    assert_local_reload_records_invalid_rag_json(pipeline_checks, generation)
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
        build_train_profile(smoke_settings),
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
