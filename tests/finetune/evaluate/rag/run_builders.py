from collections.abc import Mapping
from datetime import UTC, datetime

from kant4.finetune.evaluate.rag.evaluation_types import (
    EvaluationRun,
    EvaluationSplit,
    ItemEvaluation,
    MetricName,
    RunLabel,
    RunMeta,
)
from kant4.finetune.evaluate.rag.run_report import build_evaluation_run
from tests.finetune.evaluate.rag.builders import build_item_evaluation

CREATED_AT = datetime(2026, 12, 7, 9, 30, tzinfo=UTC)
FAITHFULNESS_AND_QUALITY = [MetricName.FAITHFULNESS, MetricName.QUALITY]


def build_meta(
    run_label: RunLabel = RunLabel.BASE,
    split: EvaluationSplit = EvaluationSplit.DEV,
    item_count: int = 2,
) -> RunMeta:
    return RunMeta(
        run_name=f"{run_label.value}-{split.value}-20261207-093000",
        run_label=run_label,
        split=split,
        dataset_file_name=f"{split.value}.jsonl",
        item_count=item_count,
        generation_model_name=f"{run_label.value}-model",
        adapter_commit_sha="abc123" if run_label is RunLabel.TUNED else None,
        prompt_version="v3",
        retrieval_mode="hybrid",
        retrieval_count=5,
        evaluation_model_name="gpt-6-luna",
        ragas_extra_metrics=["answer_relevancy"],
        created_at=CREATED_AT,
    )


def build_run(
    run_label: RunLabel,
    values_by_item: Mapping[str, Mapping[MetricName, float | None]],
    split: EvaluationSplit = EvaluationSplit.DEV,
) -> EvaluationRun:
    items: list[ItemEvaluation] = [
        build_item_evaluation(item_id, values)
        for item_id, values in values_by_item.items()
    ]
    return build_evaluation_run(
        build_meta(run_label, split, len(items)), items, FAITHFULNESS_AND_QUALITY
    )
