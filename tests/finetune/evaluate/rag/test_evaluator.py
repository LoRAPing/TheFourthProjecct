import math

from kant4.finetune.evaluate.rag.evaluation_types import (
    CollectedAnswer,
    MetricName,
    ScoreState,
)
from kant4.finetune.evaluate.rag.evaluator import (
    JUDGE_METRIC_NAMES,
    AnswerEvaluator,
    select_extra_metric_names,
)
from kant4.finetune.evaluate.rag.judge import JudgeRequest
from kant4.finetune.evaluate.rag.judge_output import JudgeOutput
from kant4.shared_model.types import AnswerStatus, ErrorCode
from kant4.util import EvaluationSettings, RagasExtraMetric
from tests.finetune.evaluate.rag.builders import (
    CONTEXT_TEXT,
    REFERENCE_ANSWER,
    build_collected,
    build_context_item,
    build_item,
    build_response,
)
from tests.finetune.evaluate.rag.fakes import FakeJudgeModel, FakeRagasMetrics

ALL_EXTRA_NAMES = [
    MetricName.ANSWER_RELEVANCY,
    MetricName.CONTEXT_RECALL,
    MetricName.CONTEXT_PRECISION,
]


def build_evaluator(
    ragas: FakeRagasMetrics | None = None,
    judge: FakeJudgeModel | None = None,
    settings: EvaluationSettings | None = None,
    extra_names: list[MetricName] | None = None,
) -> AnswerEvaluator:
    return AnswerEvaluator(
        ragas or FakeRagasMetrics(),
        judge or FakeJudgeModel(),
        settings or EvaluationSettings(),
        extra_names or [],
    )


def build_answered() -> CollectedAnswer:
    return build_collected(build_response())


async def evaluate_one(
    evaluator: AnswerEvaluator, collected: CollectedAnswer
) -> dict[MetricName, ScoreState]:
    evaluations = await evaluator.evaluate_answers([collected])
    return {name: score.state for name, score in evaluations[0].metrics.items()}


async def test_evaluate_answers_scores_every_metric_for_answered_response() -> None:
    evaluator = build_evaluator(extra_names=ALL_EXTRA_NAMES)

    evaluations = await evaluator.evaluate_answers([build_answered()])

    metrics = evaluations[0].metrics
    assert metrics[MetricName.FAITHFULNESS].value == 1.0
    assert metrics[MetricName.ANSWER_RELEVANCY].value == 0.9
    assert metrics[MetricName.CONTEXT_RECALL].value == 0.8
    assert metrics[MetricName.CONTEXT_PRECISION].value == 0.7
    assert metrics[MetricName.NUMBER_MATCH].value == 1.0
    assert metrics[MetricName.QUALITY].value == 5.0
    assert evaluations[0].request_id == "request-1"


async def test_evaluate_answers_gives_ragas_only_the_final_context_not_reference() -> (
    None
):
    ragas = FakeRagasMetrics()
    evaluator = build_evaluator(ragas=ragas, extra_names=ALL_EXTRA_NAMES)

    await evaluator.evaluate_answers([build_answered()])

    contexts_by_metric = {
        name: inputs["retrieved_contexts"]
        for name, inputs in ragas.calls
        if "retrieved_contexts" in inputs
    }
    assert set(contexts_by_metric) == {
        "faithfulness",
        "context_recall",
        "context_precision",
    }
    for contexts in contexts_by_metric.values():
        assert isinstance(contexts, list)
        assert len(contexts) == 1
        assert CONTEXT_TEXT in contexts[0]
        assert all(REFERENCE_ANSWER not in context for context in contexts)
    reference_inputs = [
        inputs["reference"] for name, inputs in ragas.calls if name == "context_recall"
    ]
    assert reference_inputs == [REFERENCE_ANSWER]


async def test_evaluate_answers_marks_faithfulness_nan_not_applicable() -> None:
    evaluator = build_evaluator(ragas=FakeRagasMetrics(faithfulness=math.nan))

    states = await evaluate_one(evaluator, build_answered())

    assert states[MetricName.FAITHFULNESS] is ScoreState.NOT_APPLICABLE


async def test_evaluate_answers_marks_out_of_range_value_unavailable() -> None:
    evaluator = build_evaluator(ragas=FakeRagasMetrics(faithfulness=1.7))

    states = await evaluate_one(evaluator, build_answered())

    assert states[MetricName.FAITHFULNESS] is ScoreState.UNAVAILABLE


async def test_evaluate_answers_keeps_other_metrics_when_one_ragas_metric_fails() -> (
    None
):
    ragas = FakeRagasMetrics(failing_names=frozenset({"context_recall"}))
    evaluator = build_evaluator(ragas=ragas, extra_names=ALL_EXTRA_NAMES)

    evaluations = await evaluator.evaluate_answers([build_answered()])

    metrics = evaluations[0].metrics
    assert metrics[MetricName.CONTEXT_RECALL].state is ScoreState.UNAVAILABLE
    assert metrics[MetricName.CONTEXT_RECALL].value is None
    assert metrics[MetricName.FAITHFULNESS].state is ScoreState.SCORED
    assert metrics[MetricName.QUALITY].state is ScoreState.SCORED


async def test_evaluate_answers_does_not_call_ragas_for_abstained_response() -> None:
    ragas = FakeRagasMetrics()
    judge = FakeJudgeModel()
    evaluator = build_evaluator(ragas=ragas, judge=judge, extra_names=ALL_EXTRA_NAMES)
    collected = build_collected(
        build_response(AnswerStatus.ABSTAINED, "자료에서 확인할 수 없습니다.")
    )

    states = await evaluate_one(evaluator, collected)

    assert ragas.calls == []
    assert states[MetricName.FAITHFULNESS] is ScoreState.NOT_APPLICABLE
    assert states[MetricName.CONTEXT_RECALL] is ScoreState.NOT_APPLICABLE
    assert states[MetricName.QUALITY] is ScoreState.SCORED
    assert judge.requests[0].answer_status == "abstained"


async def test_evaluate_answers_leaves_unfinished_clarification_unavailable() -> None:
    ragas = FakeRagasMetrics()
    judge = FakeJudgeModel()
    evaluator = build_evaluator(ragas=ragas, judge=judge)
    collected = build_collected(
        build_response(AnswerStatus.NEEDS_CLARIFICATION, "회사를 알려 주세요."),
        final_context=[],
    )

    states = await evaluate_one(evaluator, collected)

    assert ragas.calls == []
    assert judge.requests == []
    assert states[MetricName.FAITHFULNESS] is ScoreState.NOT_APPLICABLE
    for name in JUDGE_METRIC_NAMES:
        assert states[name] is ScoreState.UNAVAILABLE


async def test_evaluate_answers_marks_service_error_unavailable_without_zero() -> None:
    ragas = FakeRagasMetrics()
    judge = FakeJudgeModel()
    evaluator = build_evaluator(ragas=ragas, judge=judge)
    collected = build_collected(
        build_response(AnswerStatus.ERROR, "오류", ErrorCode.MODEL_FAILED),
        final_context=[],
    )

    evaluations = await evaluator.evaluate_answers([collected])

    assert ragas.calls == []
    assert judge.requests == []
    for score in evaluations[0].metrics.values():
        assert score.state is ScoreState.UNAVAILABLE
        assert score.value is None
    assert evaluations[0].answer_status is AnswerStatus.ERROR


async def test_evaluate_answers_marks_collection_failure_unavailable() -> None:
    evaluator = build_evaluator()
    collected = build_collected(failure_reason="답변 수집 실패(TimeoutError)")

    evaluations = await evaluator.evaluate_answers([collected])

    assert evaluations[0].failure_reason == "답변 수집 실패(TimeoutError)"
    assert evaluations[0].answer is None
    assert all(
        score.state is ScoreState.UNAVAILABLE
        for score in evaluations[0].metrics.values()
    )


async def test_evaluate_answers_marks_faithfulness_unavailable_for_empty_context() -> (
    None
):
    judge = FakeJudgeModel()
    evaluator = build_evaluator(judge=judge)
    collected = build_collected(build_response(), final_context=[])

    states = await evaluate_one(evaluator, collected)

    assert states[MetricName.FAITHFULNESS] is ScoreState.UNAVAILABLE
    assert states[MetricName.QUALITY] is ScoreState.SCORED
    assert judge.requests[0].context_blocks == []


async def test_evaluate_answers_isolates_a_failing_judge_call_to_its_item() -> None:
    judge = FakeJudgeModel(failing_questions=frozenset({"깨지는 질문"}))
    evaluator = build_evaluator(judge=judge)
    broken = build_collected(
        build_response(),
        item=build_item("1").model_copy(update={"question": "깨지는 질문"}),
    )
    healthy = build_collected(build_response(), item=build_item("2"))

    evaluations = await evaluator.evaluate_answers([broken, healthy])

    assert [evaluation.item_id for evaluation in evaluations] == ["1", "2"]
    assert evaluations[0].metrics[MetricName.QUALITY].state is ScoreState.UNAVAILABLE
    assert evaluations[0].metrics[MetricName.FAITHFULNESS].state is ScoreState.SCORED
    assert evaluations[1].metrics[MetricName.QUALITY].state is ScoreState.SCORED


class ExplodingJudgeModel:
    async def judge_answer(self, request: JudgeRequest) -> JudgeOutput:
        raise RuntimeError("unexpected")


async def test_evaluate_answers_survives_an_unexpected_error_in_one_item() -> None:
    evaluator = AnswerEvaluator(
        FakeRagasMetrics(), ExplodingJudgeModel(), EvaluationSettings(), []
    )

    evaluations = await evaluator.evaluate_answers([build_answered(), build_answered()])

    assert len(evaluations) == 2
    for evaluation in evaluations:
        assert all(
            score.state is ScoreState.UNAVAILABLE and score.value is None
            for score in evaluation.metrics.values()
        )
        assert "RuntimeError" in (evaluation.metrics[MetricName.QUALITY].reason or "")


async def test_evaluate_answers_limits_concurrent_items() -> None:
    ragas = FakeRagasMetrics(delay_seconds=0.02)
    evaluator = build_evaluator(
        ragas=ragas, settings=EvaluationSettings(max_concurrency=2)
    )
    collected_answers = [
        build_collected(build_response(), item=build_item(str(number)))
        for number in range(6)
    ]

    evaluations = await evaluator.evaluate_answers(collected_answers)

    assert len(evaluations) == 6
    assert ragas.peak_running_count == 2


async def test_evaluate_answers_returns_empty_list_for_no_answers() -> None:
    assert await build_evaluator().evaluate_answers([]) == []


async def test_evaluate_answers_sends_every_context_block_to_judge() -> None:
    judge = FakeJudgeModel()
    evaluator = build_evaluator(judge=judge)
    collected = build_collected(
        build_response(),
        final_context=[build_context_item(1), build_context_item(2, "둘째 지문")],
    )

    await evaluator.evaluate_answers([collected])

    blocks = judge.requests[0].context_blocks
    assert len(blocks) == 2
    assert blocks[1].startswith("[S2]")
    assert judge.requests[0].reference_answer == REFERENCE_ANSWER


def test_select_extra_metric_names_drops_answer_relevancy_without_embedder() -> None:
    settings = EvaluationSettings(
        ragas_extra=frozenset(
            {RagasExtraMetric.ANSWER_RELEVANCY, RagasExtraMetric.CONTEXT_RECALL}
        )
    )

    assert select_extra_metric_names(settings, has_embedder=False) == [
        MetricName.CONTEXT_RECALL
    ]
    assert select_extra_metric_names(settings, has_embedder=True) == [
        MetricName.ANSWER_RELEVANCY,
        MetricName.CONTEXT_RECALL,
    ]


def test_select_extra_metric_names_returns_nothing_when_extras_are_off() -> None:
    settings = EvaluationSettings(ragas_extra=frozenset())

    assert select_extra_metric_names(settings, has_embedder=True) == []


def test_evaluator_metric_names_list_faithfulness_extras_and_judge_metrics() -> None:
    evaluator = build_evaluator(extra_names=[MetricName.CONTEXT_PRECISION])

    assert evaluator.metric_names == [
        MetricName.FAITHFULNESS,
        MetricName.CONTEXT_PRECISION,
        *JUDGE_METRIC_NAMES,
    ]
    assert evaluator.extra_metric_names == [MetricName.CONTEXT_PRECISION]
