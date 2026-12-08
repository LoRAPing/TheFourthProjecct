from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

from kant4.finetune.evaluate.rag.errors import (
    OutputDirectoryExistsError,
    RunFileReadError,
)
from kant4.finetune.evaluate.rag.evaluation_types import (
    EvaluationRun,
    ItemEvaluation,
    MetricName,
    MetricScore,
    MetricSummary,
    RunMeta,
    ScoreState,
)

RESULTS_FILE_NAME = "results.json"
SUMMARY_FILE_NAME = "summary.md"
JSON_INDENT = 2
MEAN_DIGITS = 3
EMPTY_MEAN_TEXT = "-"
NO_ANSWER_STATUS_TEXT = "none"
RUN_TIMESTAMP_FORMAT = "%Y%m%d-%H%M%S"
RUN_NAME_OPTION = "--run-name"


def summarize_metric_scores(scores: Sequence[MetricScore]) -> MetricSummary:
    scored_values = [
        score.value
        for score in scores
        if score.state is ScoreState.SCORED and score.value is not None
    ]
    return MetricSummary(
        scored=len(scored_values),
        not_applicable=sum(
            score.state is ScoreState.NOT_APPLICABLE for score in scores
        ),
        unavailable=sum(score.state is ScoreState.UNAVAILABLE for score in scores),
        mean=sum(scored_values) / len(scored_values) if scored_values else None,
    )


def summarize_run_metrics(
    items: Sequence[ItemEvaluation], metric_names: Sequence[MetricName]
) -> dict[MetricName, MetricSummary]:
    return {
        name: summarize_metric_scores([item.metrics[name] for item in items])
        for name in metric_names
    }


def build_evaluation_run(
    meta: RunMeta, items: Sequence[ItemEvaluation], metric_names: Sequence[MetricName]
) -> EvaluationRun:
    return EvaluationRun(
        meta=meta,
        summary=summarize_run_metrics(items, metric_names),
        items=list(items),
    )


def format_mean(mean: float | None) -> str:
    return EMPTY_MEAN_TEXT if mean is None else f"{mean:.{MEAN_DIGITS}f}"


def render_meta_lines(meta: RunMeta) -> list[str]:
    adapter = meta.adapter_commit_sha or EMPTY_MEAN_TEXT
    return [
        f"# 평가 결과 {meta.run_name}",
        "",
        f"- 실행 라벨: {meta.run_label.value}",
        f"- 분할: {meta.split.value} ({meta.dataset_file_name}, {meta.item_count}문항)",
        f"- 생성 모델: {meta.generation_model_name}"
        f" (base_model_id={meta.base_model_id or EMPTY_MEAN_TEXT}, adapter={adapter})",
        f"- 프롬프트 버전: {meta.prompt_version}",
        f"- 검색: {meta.retrieval_mode}, k={meta.retrieval_count}",
        f"- 평가 모델: {meta.evaluation_model_name}",
        f"- RAGAS 선택 지표: {', '.join(meta.ragas_extra_metrics) or EMPTY_MEAN_TEXT}",
        f"- 실행 시각: {meta.created_at.isoformat()}",
    ]


def render_metric_table_lines(
    summary: dict[MetricName, MetricSummary],
) -> list[str]:
    lines = [
        "| 지표 | 평균 | scored | not_applicable | unavailable |",
        "|---|---:|---:|---:|---:|",
    ]
    lines.extend(
        f"| {name.value} | {format_mean(metric.mean)} | {metric.scored} |"
        f" {metric.not_applicable} | {metric.unavailable} |"
        for name, metric in summary.items()
    )
    return lines


def render_answer_status_line(items: Sequence[ItemEvaluation]) -> str:
    status_counts = Counter(
        item.answer_status.value if item.answer_status else NO_ANSWER_STATUS_TEXT
        for item in items
    )
    return "- 최종 응답 상태: " + ", ".join(
        f"{status}={count}" for status, count in sorted(status_counts.items())
    )


def render_run_summary_markdown(run: EvaluationRun) -> str:
    lines = [
        *render_meta_lines(run.meta),
        render_answer_status_line(run.items),
        "",
        *render_metric_table_lines(run.summary),
        "",
    ]
    return "\n".join(lines)


def format_run_timestamp(created_at: datetime) -> str:
    return created_at.strftime(RUN_TIMESTAMP_FORMAT)


def build_directory_exists_message(directory: Path, rename_option: str) -> str:
    return (
        f"결과 폴더가 이미 있다: {directory}. "
        f"덮어쓰지 않으니 {rename_option} 으로 다른 이름을 준다"
    )


def check_output_directory_absent(directory: Path, rename_option: str) -> None:
    if directory.exists():
        raise OutputDirectoryExistsError(
            build_directory_exists_message(directory, rename_option)
        )


def create_new_output_directory(directory: Path, rename_option: str) -> Path:
    directory.parent.mkdir(parents=True, exist_ok=True)
    try:
        directory.mkdir(exist_ok=False)
    except FileExistsError as error:
        raise OutputDirectoryExistsError(
            build_directory_exists_message(directory, rename_option)
        ) from error
    return directory


def write_run_files(run: EvaluationRun, output_root: Path) -> Path:
    run_directory = create_new_output_directory(
        output_root / run.meta.run_name, RUN_NAME_OPTION
    )
    (run_directory / RESULTS_FILE_NAME).write_text(
        run.model_dump_json(indent=JSON_INDENT), encoding="utf-8"
    )
    (run_directory / SUMMARY_FILE_NAME).write_text(
        render_run_summary_markdown(run), encoding="utf-8"
    )
    return run_directory


def read_run_file(path: Path) -> EvaluationRun:
    try:
        return EvaluationRun.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as error:
        raise RunFileReadError(
            f"평가 결과 파일을 읽지 못했다: {path.name} ({type(error).__name__})"
        ) from error
