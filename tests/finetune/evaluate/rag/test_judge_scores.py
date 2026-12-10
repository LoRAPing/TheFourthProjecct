from kant4.finetune.evaluate.rag.evaluation_types import MetricName, ScoreState
from kant4.finetune.evaluate.rag.judge_scores import convert_judge_output_to_metrics
from tests.finetune.evaluate.rag.builders import build_judge_output


def test_convert_judge_output_scores_applicable_metrics() -> None:
    metrics = convert_judge_output_to_metrics(
        build_judge_output(c1="pass", c2="fail", c3="pass", quality=4)
    )

    assert metrics[MetricName.NUMBER_MATCH].value == 1.0
    assert metrics[MetricName.BASIS_MATCH].value == 0.0
    assert metrics[MetricName.BASIS_MATCH].state is ScoreState.SCORED
    assert metrics[MetricName.GROUNDEDNESS].value == 1.0
    assert metrics[MetricName.QUALITY].value == 4.0


def test_convert_judge_output_skips_content_metric_for_number_question() -> None:
    metrics = convert_judge_output_to_metrics(
        build_judge_output(content_applies=False, c4="na")
    )

    assert metrics[MetricName.CONTENT_MATCH].state is ScoreState.NOT_APPLICABLE
    assert metrics[MetricName.CONTENT_MATCH].value is None


def test_convert_judge_output_skips_number_metrics_for_text_question() -> None:
    metrics = convert_judge_output_to_metrics(
        build_judge_output(
            numeric_applies=False,
            content_applies=True,
            c1="na",
            c2="na",
            c4="fail",
        )
    )

    assert metrics[MetricName.NUMBER_MATCH].state is ScoreState.NOT_APPLICABLE
    assert metrics[MetricName.BASIS_MATCH].state is ScoreState.NOT_APPLICABLE
    assert metrics[MetricName.CONTENT_MATCH].value == 0.0


def test_convert_judge_output_ignores_verdict_when_metric_does_not_apply() -> None:
    metrics = convert_judge_output_to_metrics(
        build_judge_output(numeric_applies=False, c1="fail", c2="pass")
    )

    assert metrics[MetricName.NUMBER_MATCH].state is ScoreState.NOT_APPLICABLE
    assert metrics[MetricName.BASIS_MATCH].state is ScoreState.NOT_APPLICABLE


def test_convert_judge_output_makes_unexpected_na_unavailable_not_zero() -> None:
    metrics = convert_judge_output_to_metrics(
        build_judge_output(numeric_applies=True, c1="na")
    )

    assert metrics[MetricName.NUMBER_MATCH].state is ScoreState.UNAVAILABLE
    assert metrics[MetricName.NUMBER_MATCH].value is None
