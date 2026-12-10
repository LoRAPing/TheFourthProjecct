import json
from pathlib import Path

from kant4.finetune.evaluate.dev_input import DevDataset
from kant4.finetune.evaluate.eval_conditions import (
    build_generation_conditions,
    confirm_generation_conditions,
)
from kant4.finetune.evaluate.eval_length import apply_eval_length_to_target
from kant4.finetune.evaluate.eval_preparation import EvalInputs
from kant4.finetune.evaluate.eval_settings import EvalRunSettings
from kant4.finetune.evaluate.experiment_loader import (
    EvalLengthRecord,
    EvalTarget,
    build_current_training_prompt_record,
    load_eval_target,
)
from kant4.finetune.evaluate.judge_settings import JudgeRunSettings
from kant4.finetune.train.jsonl_source import JsonObject, QaRecord
from kant4.finetune.train.manifests import (
    DATASET_MANIFEST_FILENAME,
    RUN_MANIFEST_FILENAME,
    RunStatus,
)
from kant4.finetune.train.settings import (
    SftRunSettings,
    build_actual_config,
    build_train_profile,
)
from kant4.util import ModelEndpointSettings, TransportKind

SAMPLE_MODEL_ID = "unsloth/Qwen3-14B"
SAMPLE_TOTAL_STEPS = 3
SAMPLE_EXPERIMENT_ID = "LJS-20261208-093000-curated-b8x2-r64"
SAMPLE_EVAL_DIRNAME = "evaluation/dev"
SAMPLE_DEV_FILE_SHA256 = "2" * 64
SAMPLE_JUDGE_MODEL_NAME = "judge-model"
SAMPLE_QUANTIZATION = "int8"
SAMPLE_TRAINING_MAX_TOTAL_TOKENS = 4096
SAMPLE_EVAL_LENGTH = EvalLengthRecord(
    eval_max_total_tokens=6537, dev_longest_prompt_length=6025
)
FINAL_ADAPTER_FILES = (
    "adapter_model.safetensors",
    "adapter_config.json",
    "tokenizer_config.json",
)


def build_dev_row(record_id: str, question: str = "매출액은?") -> dict[str, object]:
    return {
        "id": record_id,
        "context": "연결 매출액은 1조 2,345억원이다.",
        "question": question,
        "answer": "1조 2,345억원",
        "doc_id": "doc-1",
        "company": "가나전자",
        "doc_type": "사업보고서",
    }


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def build_actual_config_payload(quantization: str | None) -> dict[str, object]:
    settings = SftRunSettings(
        dataset_path="train.jsonl",
        dataset_type="curated",
        total_steps=SAMPLE_TOTAL_STEPS,
        model_id=SAMPLE_MODEL_ID,
    )
    actual_config: dict[str, object] = {
        **build_actual_config(
            settings, build_train_profile(settings), settings.max_total_tokens
        )
    }
    del actual_config["quantization"]
    if quantization is not None:
        actual_config["quantization"] = quantization
    return actual_config


def build_run_manifest_payload(
    status: RunStatus,
    training_steps: int | None,
    quantization: str | None = SAMPLE_QUANTIZATION,
) -> dict[str, object]:
    actual_config = build_actual_config_payload(quantization)
    return {
        "experiment_id": SAMPLE_EXPERIMENT_ID,
        "dataset_manifest": DATASET_MANIFEST_FILENAME,
        "train_samples": 4,
        "selected_row_numbers": [1, 2, 3, 4],
        "model_id": SAMPLE_MODEL_ID,
        "model_revision": None,
        "weight_repo_id": None,
        "weight_revision": None,
        "framework": "unsloth",
        "training_method": "8bit LoRA SFT",
        "quantization": {},
        "requested_config": actual_config,
        "actual_config": actual_config,
        "environment": {},
        "training_steps": training_steps,
        "peak_vram_gib": None,
        "peak_vram_basis": None,
        "training_time_seconds": None,
        "final_loss": None,
        "checkpoint_path": None,
        "status": status,
        "failure_stage": None,
        "huggingface_repo_id": None,
        "huggingface_branch": None,
        "huggingface_commit_sha": None,
        "upload_status": "not_run",
        "hub_reload_status": "not_run",
        "base_weights_restore_status": "not_run",
        "restored_weight_repo_id": None,
        "restored_weight_revision": None,
        "pipeline_checks": {},
        "updated_at": "2026-12-08T00:30:00+00:00",
    }


def build_dataset_manifest_payload() -> dict[str, object]:
    return {
        "dataset_name": "FinDartBench",
        "dataset_source": "davidkim205/FinDartBench",
        "dataset_version": None,
        "dataset_type": "curated",
        "source_path": "train.jsonl",
        "file_sha256": "0" * 64,
        "field_mapping": {},
        "training_examples_sha256": "1" * 64,
        "total_samples": 4,
        "valid_samples": 4,
        "excluded_samples": 0,
        "excluded_rows": [],
        "required_fields": ["context", "question", "answer|reference_answer"],
        "max_total_tokens": 4096,
        **build_current_training_prompt_record(),
        "include_over_limit_samples": True,
        "created_at": "2026-12-08T00:00:00+00:00",
    }


def create_run_dir(
    run_dir: Path,
    status: RunStatus = "completed",
    training_steps: int | None = SAMPLE_TOTAL_STEPS,
    with_adapter: bool = True,
    quantization: str | None = SAMPLE_QUANTIZATION,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / RUN_MANIFEST_FILENAME).write_text(
        json.dumps(build_run_manifest_payload(status, training_steps, quantization)),
        encoding="utf-8",
    )
    (run_dir / DATASET_MANIFEST_FILENAME).write_text(
        json.dumps(build_dataset_manifest_payload()), encoding="utf-8"
    )
    if with_adapter:
        adapter_dir = run_dir / "final_adapter"
        adapter_dir.mkdir()
        for file_name in FINAL_ADAPTER_FILES:
            (adapter_dir / file_name).write_text("{}", encoding="utf-8")
    return run_dir


def rewrite_include_over_limit_samples(run_dir: Path, value: bool | None) -> None:
    manifest_path = run_dir / DATASET_MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if value is None:
        del manifest["include_over_limit_samples"]
    else:
        manifest["include_over_limit_samples"] = value
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def build_eval_target(
    run_dir: Path,
    quantization: str = SAMPLE_QUANTIZATION,
    include_over_limit_samples: bool | None = True,
) -> EvalTarget:
    create_run_dir(run_dir, quantization=quantization)
    rewrite_include_over_limit_samples(run_dir, include_over_limit_samples)
    return load_eval_target(run_dir, "dev.jsonl", SAMPLE_EVAL_DIRNAME)


def build_qa_record(record_id: str) -> QaRecord:
    return QaRecord(
        context="연결 매출액은 1조 2,345억원이다.",
        question="매출액은?",
        reference_answer="1조 2,345억원",
        record_id=record_id,
        doc_id="doc-1",
    )


def build_promptable_qa_record(
    record_id: str, context: str = "연결 매출액은 1조 2,345억원이다."
) -> QaRecord:
    return QaRecord(
        context=context,
        question="매출액은?",
        reference_answer="1조 2,345억원",
        record_id=record_id,
        doc_id="doc-1",
        source="가나전자_사업보고서.md",
        company="가나전자",
        doc_type="사업보고서",
    )


def build_eval_inputs(
    targets: list[EvalTarget],
    records: list[QaRecord],
    judge_max_concurrency: int = 2,
    dev_file_sha256: str = SAMPLE_DEV_FILE_SHA256,
    field_mapping: dict[str, str] | None = None,
) -> EvalInputs:
    return EvalInputs(
        settings=EvalRunSettings(
            dev_path="dev.jsonl",
            run_dirs=tuple(str(target.run_dir) for target in targets),
            field_mapping=field_mapping or {},
            judge_model_name=SAMPLE_JUDGE_MODEL_NAME,
            judge_max_concurrency=judge_max_concurrency,
        ),
        dev_dataset=DevDataset(
            path=Path("dev.jsonl"), file_sha256=dev_file_sha256, records=records
        ),
        records=records,
        targets=targets,
        rejected_run_dirs=[],
    )


def record_generation_conditions(
    target: EvalTarget, dev_file_sha256: str = SAMPLE_DEV_FILE_SHA256
) -> None:
    inputs = build_eval_inputs([target], [], dev_file_sha256=dev_file_sha256)
    confirm_generation_conditions(
        target.eval_paths,
        build_generation_conditions(
            apply_eval_length_to_target(target, SAMPLE_EVAL_LENGTH),
            inputs.dev_dataset,
            {},
        ),
    )


def build_judge_settings(
    model_name: str = SAMPLE_JUDGE_MODEL_NAME, max_new_tokens: int = 256
) -> JudgeRunSettings:
    return JudgeRunSettings(
        endpoint=ModelEndpointSettings(
            transport=TransportKind.OPENAI,
            base_url="https://api.openai.invalid",
            model_name=model_name,
        ),
        max_new_tokens=max_new_tokens,
    )


def build_generation_line(
    record_id: str,
    answer_text: str | None = None,
    skip_reason: str | None = None,
    stopped_by_end_token: bool = True,
    prompt_length: int = 100,
) -> JsonObject:
    rag_answer = json.dumps(
        {"status": "answered", "answer": f"{record_id} 답변", "source_ids": ["S1"]},
        ensure_ascii=False,
    )
    text = None if skip_reason is not None else answer_text or rag_answer
    return {
        "record_id": record_id,
        "prompt_length": prompt_length,
        "max_new_tokens": 512,
        "skip_reason": skip_reason,
        "generated_token_count": 0 if text is None else 20,
        "stopped_by_end_token": stopped_by_end_token and text is not None,
        "answer_text": text,
        "rag_json_valid": None if text is None else answer_text is None,
        "rag_json_error": None,
        "generated_at": "2026-12-08T01:00:00+00:00",
    }
