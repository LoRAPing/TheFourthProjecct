from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from kant4.finetune.evaluate.rag.errors import EvaluationSetupError
from kant4.finetune.evaluate.rag.evaluation_types import (
    EvaluationItem,
    EvaluationSplit,
    MetricName,
    RunLabel,
    RunMeta,
)
from kant4.finetune.evaluate.rag.run_report import format_run_timestamp
from kant4.model_client.factory import build_model_ref, select_generation_settings
from kant4.rag.prompting import PROMPT_VERSION
from kant4.shared_model.types import ModelRole
from kant4.util import EvaluationSettings, SessionStoreKind, Settings

RUN_LABEL_ROLES: dict[RunLabel, ModelRole] = {
    RunLabel.BASE: ModelRole.BASE,
    RunLabel.TUNED: ModelRole.TUNED,
}


@dataclass(frozen=True)
class RunIdentity:
    run_name: str
    run_label: RunLabel
    split: EvaluationSplit
    dataset_path: Path
    created_at: datetime


def find_generation_role(run_label: RunLabel) -> ModelRole:
    return RUN_LABEL_ROLES[run_label]


def build_default_run_name(
    run_label: RunLabel, split: EvaluationSplit, created_at: datetime
) -> str:
    return f"{run_label.value}-{split.value}-{format_run_timestamp(created_at)}"


def check_session_store_ready(
    settings: Settings, items: Sequence[EvaluationItem]
) -> None:
    needs_session = any(item.clarification_reply is not None for item in items)
    if needs_session and settings.session.store is SessionStoreKind.NONE:
        raise EvaluationSetupError(
            "되묻기 문항을 이어 보내려면 "
            "SESSION_STORE=postgres 와 DATABASE_URL 이 필요하다"
        )


def build_run_meta(
    identity: RunIdentity,
    item_count: int,
    settings: Settings,
    evaluation_settings: EvaluationSettings,
    extra_metric_names: Sequence[MetricName],
) -> RunMeta:
    role = find_generation_role(identity.run_label)
    model_ref = build_model_ref(select_generation_settings(settings, role), role)
    return RunMeta(
        run_name=identity.run_name,
        run_label=identity.run_label,
        split=identity.split,
        dataset_file_name=identity.dataset_path.name,
        item_count=item_count,
        generation_model_name=model_ref.model_name,
        base_model_id=model_ref.base_model_id,
        adapter_commit_sha=model_ref.adapter_commit_sha,
        prompt_version=PROMPT_VERSION,
        retrieval_mode=settings.retrieval.default_mode.value,
        retrieval_count=settings.retrieval.default_count,
        evaluation_model_name=evaluation_settings.model_name,
        ragas_extra_metrics=[name.value for name in extra_metric_names],
        created_at=identity.created_at,
    )
