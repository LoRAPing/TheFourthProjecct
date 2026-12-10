from kant4.finetune.evaluate.rag.evaluation_types import MetricName, MetricScore
from kant4.finetune.evaluate.rag.judge_output import (
    ApplicableVerdict,
    JudgeApplicability,
    JudgeOutput,
    PassFailVerdict,
)
from kant4.finetune.evaluate.rag.metric_scores import (
    build_not_applicable_metric,
    build_scored_metric,
    build_unavailable_metric,
)

PASS_VALUE = 1.0
FAIL_VALUE = 0.0
UNEXPECTED_NA_REASON = "적용 문항인데 심사가 해당 없음으로 답했다"


def convert_verdict_to_value(verdict: PassFailVerdict) -> float:
    return PASS_VALUE if verdict == "pass" else FAIL_VALUE


def convert_applicable_item_to_metric(
    verdict: ApplicableVerdict, evidence: str, *, applies: bool, skip_reason: str
) -> MetricScore:
    if not applies:
        return build_not_applicable_metric(skip_reason)
    if verdict == "na":
        return build_unavailable_metric(UNEXPECTED_NA_REASON)
    return build_scored_metric(convert_verdict_to_value(verdict), evidence)


def convert_numeric_item_to_metric(
    verdict: ApplicableVerdict, evidence: str, applicability: JudgeApplicability
) -> MetricScore:
    return convert_applicable_item_to_metric(
        verdict,
        evidence,
        applies=applicability.numeric_metrics_apply,
        skip_reason=applicability.reason,
    )


def convert_content_item_to_metric(
    verdict: ApplicableVerdict, evidence: str, applicability: JudgeApplicability
) -> MetricScore:
    return convert_applicable_item_to_metric(
        verdict,
        evidence,
        applies=applicability.content_metric_applies,
        skip_reason=applicability.reason,
    )


def convert_judge_output_to_metrics(
    output: JudgeOutput,
) -> dict[MetricName, MetricScore]:
    applicability = output.applicability
    return {
        MetricName.NUMBER_MATCH: convert_numeric_item_to_metric(
            output.c1.verdict, output.c1.evidence, applicability
        ),
        MetricName.BASIS_MATCH: convert_numeric_item_to_metric(
            output.c2.verdict, output.c2.evidence, applicability
        ),
        MetricName.GROUNDEDNESS: build_scored_metric(
            convert_verdict_to_value(output.c3.verdict), output.c3.evidence
        ),
        MetricName.CONTENT_MATCH: convert_content_item_to_metric(
            output.c4.verdict, output.c4.evidence, applicability
        ),
        MetricName.QUALITY: build_scored_metric(
            float(output.q.score), output.q.evidence
        ),
    }
