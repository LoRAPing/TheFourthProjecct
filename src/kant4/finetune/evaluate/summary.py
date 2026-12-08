from collections import Counter
from collections.abc import Callable, Sequence
from typing import TypedDict

from kant4.finetune.evaluate.eval_storage import RECORD_ID_KEY
from kant4.finetune.evaluate.judge_prompt_text import (
    BASIS_MATCH_KEY,
    CONTENT_MATCH_KEY,
    GROUNDING_KEY,
    NUMERIC_MATCH_KEY,
    QUALITY_KEY,
)
from kant4.finetune.evaluate.judging import (
    AnswerJudgement,
    CriterionJudgement,
    JudgingOutcome,
)
from kant4.finetune.evaluate.output_checks import MachineCheckSummary
from kant4.finetune.train.jsonl_source import JsonObject

CRITERION_READERS: dict[str, Callable[[AnswerJudgement], CriterionJudgement]] = {
    NUMERIC_MATCH_KEY: lambda judgement: judgement.numeric_match,
    BASIS_MATCH_KEY: lambda judgement: judgement.basis_match,
    GROUNDING_KEY: lambda judgement: judgement.grounding,
    CONTENT_MATCH_KEY: lambda judgement: judgement.content_match,
}
RATE_DECIMALS = 4


class CriterionRate(TypedDict):
    pass_count: int
    fail_count: int
    na_count: int
    pass_rate: float | None


class JudgingSummary(TypedDict):
    judged_rows: int
    failed_rows: int
    failure_kind_counts: dict[str, int]
    not_judged_rows: int
    criteria: dict[str, CriterionRate]
    quality_mean: float | None
    quality_score_counts: dict[str, int]


class EvalSummary(TypedDict):
    run_dir: str
    experiment_id: str
    eval_rows: int
    machine_checks: MachineCheckSummary
    judging: JudgingSummary


def calculate_criterion_rate(
    criterion_judgements: Sequence[CriterionJudgement],
) -> CriterionRate:
    verdict_counts = Counter(judgement.verdict for judgement in criterion_judgements)
    decided_count = verdict_counts["pass"] + verdict_counts["fail"]
    return CriterionRate(
        pass_count=verdict_counts["pass"],
        fail_count=verdict_counts["fail"],
        na_count=verdict_counts["na"],
        pass_rate=(
            round(verdict_counts["pass"] / decided_count, RATE_DECIMALS)
            if decided_count
            else None
        ),
    )


def calculate_quality_mean(judgements: Sequence[AnswerJudgement]) -> float | None:
    if not judgements:
        return None
    total_score = sum(judgement.quality.score for judgement in judgements)
    return round(total_score / len(judgements), RATE_DECIMALS)


def summarize_judgements(
    outcomes: Sequence[JudgingOutcome], eval_rows: int
) -> JudgingSummary:
    judgements = [
        outcome.judgement for outcome in outcomes if outcome.judgement is not None
    ]
    failure_kinds = Counter(
        outcome.failure.kind for outcome in outcomes if outcome.failure is not None
    )
    return JudgingSummary(
        judged_rows=len(judgements),
        failed_rows=sum(failure_kinds.values()),
        failure_kind_counts=dict(sorted(failure_kinds.items())),
        not_judged_rows=eval_rows - len(outcomes),
        criteria={
            criterion_key: calculate_criterion_rate(
                [read_criterion(judgement) for judgement in judgements]
            )
            for criterion_key, read_criterion in CRITERION_READERS.items()
        },
        quality_mean=calculate_quality_mean(judgements),
        quality_score_counts={
            str(score): count
            for score, count in sorted(
                Counter(judgement.quality.score for judgement in judgements).items()
            )
        },
    )


def keep_selected_lines(
    lines: Sequence[JsonObject], selected_ids: set[str]
) -> list[JsonObject]:
    return [line for line in lines if line.get(RECORD_ID_KEY) in selected_ids]


def build_eval_summary(
    run_dir: str,
    experiment_id: str,
    selected_ids: set[str],
    machine_checks: MachineCheckSummary,
    judgement_lines: Sequence[JsonObject],
) -> EvalSummary:
    outcomes = [
        JudgingOutcome.model_validate(line)
        for line in keep_selected_lines(judgement_lines, selected_ids)
    ]
    return EvalSummary(
        run_dir=run_dir,
        experiment_id=experiment_id,
        eval_rows=len(selected_ids),
        machine_checks=machine_checks,
        judging=summarize_judgements(outcomes, len(selected_ids)),
    )


def format_rate(rate: float | None) -> str:
    return "-" if rate is None else f"{rate * 100:.1f}%"


def render_criterion_rows(criteria: dict[str, CriterionRate]) -> list[str]:
    return [
        f"| {criterion_key} | {format_rate(rate['pass_rate'])} | "
        f"{rate['pass_count']} | {rate['fail_count']} | {rate['na_count']} |"
        for criterion_key, rate in criteria.items()
    ]


def describe_training_length_policy(include_over_limit_samples: bool) -> str:
    if include_over_limit_samples:
        return "소프트 기준: 학습처럼 이 행도 자르지 않고 생성 · 채점"
    return "하드 기준: 학습처럼 이 행은 생성하지 않고 건너뜀"


def render_summary_markdown(summary: EvalSummary) -> str:
    judging = summary["judging"]
    machine_checks = summary["machine_checks"]
    quality_mean = judging["quality_mean"]
    length_policy = describe_training_length_policy(
        machine_checks["include_over_limit_samples"]
    )
    lines = [
        f"# dev 평가 요약: {summary['experiment_id']}",
        "",
        f"- 실행 폴더: `{summary['run_dir']}`",
        f"- 평가 행: {summary['eval_rows']}",
        f"- 채점 성공 {judging['judged_rows']} · 채점 실패 {judging['failed_rows']} "
        f"{judging['failure_kind_counts']} · 미채점 {judging['not_judged_rows']}",
        "",
        "| 지표 | 합격률(na 제외) | pass | fail | na |",
        "|---|---|---|---|---|",
        *render_criterion_rows(judging["criteria"]),
        "",
        f"- {QUALITY_KEY} 평균: {'-' if quality_mean is None else quality_mean} "
        f"(점수 분포 {judging['quality_score_counts']})",
        "",
        "## 기계 검사",
        "",
        f"- 생성 {machine_checks['generated_rows']} · "
        f"건너뜀 {machine_checks['skipped_rows']}",
        "- 학습 기준 길이(max_total_tokens "
        f"{machine_checks['training_max_total_tokens']})를 넘는 입력 "
        f"{machine_checks['prompt_over_training_length_rows']}행 ({length_policy})",
        f"- RAG JSON 통과 {machine_checks['rag_json_valid_rows']} · "
        f"실패 {machine_checks['rag_json_invalid_rows']}",
        f"- status 분포: {machine_checks['status_counts']}",
        f"- 끝 토큰 정지 {machine_checks['stopped_by_end_token_rows']} · "
        f"미정지 {machine_checks['not_stopped_rows']}",
        f"- 생성 토큰 평균 {machine_checks['mean_generated_tokens']} · "
        f"최대 {machine_checks['max_generated_tokens']}",
    ]
    return "\n".join(lines) + "\n"
