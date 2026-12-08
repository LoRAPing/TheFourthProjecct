from datetime import datetime
from pathlib import Path

from kant4.finetune.evaluate.rag.errors import RunComparisonMismatchError
from kant4.finetune.evaluate.rag.evaluation_types import (
    EvaluationRun,
    EvaluationSplit,
    ItemEvaluation,
    MetricComparison,
    MetricName,
    RunComparison,
    RunLabel,
    ScoreState,
)
from kant4.finetune.evaluate.rag.run_report import (
    JSON_INDENT,
    create_new_output_directory,
    format_mean,
    format_run_timestamp,
)

COMPARISON_FILE_NAME = "comparison.json"
COMPARISON_SUMMARY_FILE_NAME = "comparison.md"
COMPARISON_NAME_PREFIX = "compare"
COMPARISON_NAME_OPTION = "--name"
DELTA_DIGITS = 3


SAME_SETTING_FIELD_LABELS = {
    "dataset_file_name": "평가 파일",
    "prompt_version": "프롬프트 버전",
    "retrieval_mode": "검색 방식",
    "retrieval_count": "검색 개수",
    "evaluation_model_name": "평가 모델",
}


def check_runs_share_settings(base: EvaluationRun, tuned: EvaluationRun) -> None:
    for field_name, label in SAME_SETTING_FIELD_LABELS.items():
        if getattr(base.meta, field_name) != getattr(tuned.meta, field_name):
            raise RunComparisonMismatchError(f"두 결과의 {label}이(가) 다르다")


def check_runs_comparable(base: EvaluationRun, tuned: EvaluationRun) -> None:
    if base.meta.run_label is not RunLabel.BASE:
        raise RunComparisonMismatchError("첫 번째 결과의 실행 라벨이 base 가 아니다")
    if tuned.meta.run_label is not RunLabel.TUNED:
        raise RunComparisonMismatchError("두 번째 결과의 실행 라벨이 tuned 가 아니다")
    if base.meta.split is not tuned.meta.split:
        raise RunComparisonMismatchError("두 결과의 분할(dev/test)이 다르다")
    base_ids = {item.item_id for item in base.items}
    tuned_ids = {item.item_id for item in tuned.items}
    if base_ids != tuned_ids:
        raise RunComparisonMismatchError("두 결과의 문항 id 가 다르다")
    check_runs_share_settings(base, tuned)


def read_scored_value(item: ItemEvaluation, name: MetricName) -> float | None:
    score = item.metrics.get(name)
    if score is None or score.state is not ScoreState.SCORED:
        return None
    return score.value


def compare_metric(
    base_items: dict[str, ItemEvaluation],
    tuned_items: dict[str, ItemEvaluation],
    name: MetricName,
) -> MetricComparison:
    base_values: list[float] = []
    tuned_values: list[float] = []
    for item_id, base_item in base_items.items():
        base_value = read_scored_value(base_item, name)
        tuned_value = read_scored_value(tuned_items[item_id], name)
        if base_value is not None and tuned_value is not None:
            base_values.append(base_value)
            tuned_values.append(tuned_value)
    if not base_values:
        return MetricComparison(paired_count=0)
    base_mean = sum(base_values) / len(base_values)
    tuned_mean = sum(tuned_values) / len(tuned_values)
    return MetricComparison(
        paired_count=len(base_values),
        base_mean=base_mean,
        tuned_mean=tuned_mean,
        delta=tuned_mean - base_mean,
    )


def compare_runs(base: EvaluationRun, tuned: EvaluationRun) -> RunComparison:
    check_runs_comparable(base, tuned)
    base_items = {item.item_id: item for item in base.items}
    tuned_items = {item.item_id: item for item in tuned.items}
    shared_names = [name for name in base.summary if name in tuned.summary]
    return RunComparison(
        base_meta=base.meta,
        tuned_meta=tuned.meta,
        item_count=len(base_items),
        metrics={
            name: compare_metric(base_items, tuned_items, name) for name in shared_names
        },
    )


def build_default_comparison_name(split: EvaluationSplit, created_at: datetime) -> str:
    return f"{COMPARISON_NAME_PREFIX}-{split.value}-{format_run_timestamp(created_at)}"


def format_delta(delta: float | None) -> str:
    return "-" if delta is None else f"{delta:+.{DELTA_DIGITS}f}"


def render_comparison_markdown(comparison: RunComparison) -> str:
    lines = [
        f"# base vs tuned 비교 ({comparison.base_meta.split.value})",
        "",
        f"- base: {comparison.base_meta.run_name}"
        f" ({comparison.base_meta.generation_model_name})",
        f"- tuned: {comparison.tuned_meta.run_name}"
        f" ({comparison.tuned_meta.generation_model_name},"
        f" adapter={comparison.tuned_meta.adapter_commit_sha or '-'})",
        f"- 문항 수: {comparison.item_count}",
        "- 평균은 두 실행 모두 scored 인 문항만으로 계산한다",
        "",
        "| 지표 | 짝 문항 | base | tuned | 차이(tuned-base) |",
        "|---|---:|---:|---:|---:|",
    ]
    lines.extend(
        f"| {name.value} | {metric.paired_count} | {format_mean(metric.base_mean)} |"
        f" {format_mean(metric.tuned_mean)} | {format_delta(metric.delta)} |"
        for name, metric in comparison.metrics.items()
    )
    return "\n".join([*lines, ""])


def write_comparison_files(
    comparison: RunComparison, output_root: Path, comparison_name: str
) -> Path:
    comparison_directory = create_new_output_directory(
        output_root / comparison_name, COMPARISON_NAME_OPTION
    )
    (comparison_directory / COMPARISON_FILE_NAME).write_text(
        comparison.model_dump_json(indent=JSON_INDENT), encoding="utf-8"
    )
    (comparison_directory / COMPARISON_SUMMARY_FILE_NAME).write_text(
        render_comparison_markdown(comparison), encoding="utf-8"
    )
    return comparison_directory
