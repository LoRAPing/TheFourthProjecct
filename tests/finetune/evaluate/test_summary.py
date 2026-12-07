import json

from kant4.finetune.evaluate.judging import (
    AnswerJudgement,
    CriterionJudgement,
    JudgingFailure,
    JudgingFailureKind,
    JudgingOutcome,
    QualityJudgement,
)
from kant4.finetune.evaluate.summary import (
    build_eval_summary,
    calculate_criterion_rate,
    render_summary_markdown,
)
from kant4.finetune.train.jsonl_source import JsonObject, JsonValue
from kant4.shared_model.types import ModelRef, ModelRole
from tests.finetune.evaluate.run_dir_builders import build_generation_line

JUDGE_MODEL = ModelRef(role=ModelRole.JUDGE, model_name="judge-model")


def build_criterion(verdict: str) -> CriterionJudgement:
    return CriterionJudgement.model_validate(
        {"evidence": "근거", "verdict": verdict, "reason": "이유"}
    )


def build_outcome_line(
    record_id: str,
    numeric_verdict: str | None,
    quality_score: int = 4,
    failure_kind: JudgingFailureKind = "json_invalid",
) -> JsonObject:
    judgement = (
        None
        if numeric_verdict is None
        else AnswerJudgement.model_validate(
            {
                "C1": build_criterion(numeric_verdict),
                "C2": build_criterion("pass"),
                "C3": build_criterion("fail"),
                "C4": build_criterion("na"),
                "Q": QualityJudgement(evidence="근거", score=quality_score),
            }
        )
    )
    outcome = JudgingOutcome(
        record_id=record_id,
        judge_model=JUDGE_MODEL,
        prompt_version="judge-v1",
        input_hash="hash",
        response_status="completed",
        raw_text="원문",
        judgement=judgement,
        failure=(
            JudgingFailure(kind=failure_kind, detail="깨짐")
            if judgement is None
            else None
        ),
    )
    line: JsonValue = json.loads(outcome.model_dump_json(by_alias=True))
    assert isinstance(line, dict)
    return line


def test_calculate_criterion_rate_excludes_na_from_denominator() -> None:
    rate = calculate_criterion_rate(
        [build_criterion("pass"), build_criterion("fail"), build_criterion("na")]
    )
    assert rate == {"pass_count": 1, "fail_count": 1, "na_count": 1, "pass_rate": 0.5}


def test_calculate_criterion_rate_returns_none_when_all_na() -> None:
    assert calculate_criterion_rate([build_criterion("na")])["pass_rate"] is None


def test_build_eval_summary_aggregates_selected_records_only() -> None:
    summary = build_eval_summary(
        run_dir="run",
        experiment_id="experiment",
        selected_ids={"q1", "q2", "q3", "q4"},
        generation_lines=[build_generation_line("q1"), build_generation_line("q9")],
        judgement_lines=[
            build_outcome_line("q1", "pass", 5),
            build_outcome_line("q2", "na", 3),
            build_outcome_line("q3", None),
            build_outcome_line("q9", "fail", 1),
        ],
    )
    judging = summary["judging"]
    assert summary["eval_rows"] == 4
    assert summary["machine_checks"]["total_rows"] == 1
    assert judging["judged_rows"] == 2
    assert judging["failed_rows"] == 1
    assert judging["failure_kind_counts"] == {"json_invalid": 1}
    assert judging["not_judged_rows"] == 1
    assert judging["criteria"]["C1"]["pass_rate"] == 1.0
    assert judging["criteria"]["C1"]["na_count"] == 1
    assert judging["criteria"]["C3"]["pass_rate"] == 0.0
    assert judging["criteria"]["C4"]["pass_rate"] is None
    assert judging["quality_mean"] == 4.0
    assert judging["quality_score_counts"] == {"3": 1, "5": 1}


def test_render_summary_markdown_shows_rates_and_quality_mean() -> None:
    summary = build_eval_summary(
        run_dir="run",
        experiment_id="experiment",
        selected_ids={"q1"},
        generation_lines=[build_generation_line("q1")],
        judgement_lines=[build_outcome_line("q1", "pass", 5)],
    )
    markdown = render_summary_markdown(summary)
    assert "# dev 평가 요약: experiment" in markdown
    assert "| C1 | 100.0% | 1 | 0 | 0 |" in markdown
    assert "| C4 | - | 0 | 0 | 1 |" in markdown
    assert "Q 평균: 5.0" in markdown


def test_build_eval_summary_counts_unusable_reply_failures_by_kind() -> None:
    summary = build_eval_summary(
        run_dir="run",
        experiment_id="experiment",
        selected_ids={"q1", "q2", "q3"},
        generation_lines=[],
        judgement_lines=[
            build_outcome_line("q1", None, failure_kind="reply_unusable"),
            build_outcome_line("q2", None),
        ],
    )
    judging = summary["judging"]
    assert judging["failed_rows"] == 2
    assert judging["failure_kind_counts"] == {"json_invalid": 1, "reply_unusable": 1}
    assert judging["not_judged_rows"] == 1
