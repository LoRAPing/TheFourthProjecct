import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TypedDict

from kant4.finetune.evaluate.code_version import read_git_commit
from kant4.finetune.evaluate.dev_input import DevDataset
from kant4.finetune.evaluate.eval_conditions import EvalConditions
from kant4.finetune.evaluate.eval_preparation import EvalInputs
from kant4.finetune.evaluate.experiment_loader import EvalTarget
from kant4.finetune.evaluate.judge_settings import JudgeRunSettings
from kant4.finetune.train.jsonl_source import JsonObject, JsonValue
from kant4.finetune.train.manifests import format_utc_timestamp
from kant4.shared_model.types import ModelRef


class DevInputRecord(TypedDict):
    path: str
    total_rows: int
    eval_rows: int
    max_eval_rows: int | None


class EvalManifest(TypedDict):
    run_dir: str
    experiment_id: str
    eval_dir: str
    dev: DevInputRecord
    conditions: EvalConditions
    judge_model_ref: JsonObject
    code_git_commit: str | None
    created_at: str


@dataclass(frozen=True)
class EvalProvenance:
    dev_dataset: DevDataset
    eval_rows: int
    max_eval_rows: int | None
    field_mapping: dict[str, str]
    judge_model: ModelRef
    judge_settings: JudgeRunSettings
    metrics_document: str
    code_git_commit: str | None
    created_at: datetime


def convert_model_ref_to_json(model_ref: ModelRef) -> JsonObject:
    model_ref_json: JsonValue = json.loads(model_ref.model_dump_json())
    if not isinstance(model_ref_json, dict):
        raise TypeError("ModelRef 를 JSON 객체로 바꾸지 못했다")
    return model_ref_json


def build_eval_manifest(
    target: EvalTarget, provenance: EvalProvenance, conditions: EvalConditions
) -> EvalManifest:
    dev_dataset = provenance.dev_dataset
    return EvalManifest(
        run_dir=str(target.run_dir),
        experiment_id=target.experiment_id,
        eval_dir=str(target.eval_paths.eval_dir),
        dev=DevInputRecord(
            path=str(dev_dataset.path),
            total_rows=len(dev_dataset.records),
            eval_rows=provenance.eval_rows,
            max_eval_rows=provenance.max_eval_rows,
        ),
        conditions=conditions,
        judge_model_ref=convert_model_ref_to_json(provenance.judge_model),
        code_git_commit=provenance.code_git_commit,
        created_at=format_utc_timestamp(provenance.created_at),
    )


def build_eval_provenance(
    inputs: EvalInputs,
    judge_model: ModelRef,
    judge_settings: JudgeRunSettings,
    metrics_document: str,
    repo_dir: str | Path,
) -> EvalProvenance:
    return EvalProvenance(
        dev_dataset=inputs.dev_dataset,
        eval_rows=len(inputs.records),
        max_eval_rows=inputs.settings.max_eval_rows,
        field_mapping=dict(inputs.settings.field_mapping),
        judge_model=judge_model,
        judge_settings=judge_settings,
        metrics_document=metrics_document,
        code_git_commit=read_git_commit(repo_dir),
        created_at=datetime.now(UTC),
    )
