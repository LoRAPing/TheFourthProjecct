from kant4.finetune.evaluate.rag.answer_collection import AnswerCollector
from kant4.finetune.evaluate.rag.evaluation_run import run_evaluation
from kant4.finetune.evaluate.rag.evaluation_types import MetricName, ScoreState
from kant4.finetune.evaluate.rag.evaluator import AnswerEvaluator
from kant4.observability import NoopTraceRecorder
from kant4.shared_model.types import QAResult, QueryRequest
from kant4.util import EvaluationSettings
from tests.finetune.evaluate.rag.builders import (
    CLARIFICATION_REPLY,
    build_context_item,
    build_item,
    build_response,
)
from tests.finetune.evaluate.rag.fakes import (
    FakeAnswerService,
    FakeJudgeModel,
    FakeRagasMetrics,
    build_clarifying_result,
)
from tests.finetune.evaluate.rag.run_builders import build_meta


def answer_or_fail(request: QueryRequest) -> QAResult:
    if request.question == "실패 질문":
        raise RuntimeError
    if request.question == CLARIFICATION_REPLY:
        return QAResult(response=build_response(), final_context=[build_context_item()])
    if request.session_id is not None:
        return build_clarifying_result()
    return QAResult(response=build_response(), final_context=[build_context_item()])


async def test_run_evaluation_builds_a_run_with_summary_over_all_items() -> None:
    settings = EvaluationSettings(max_concurrency=2)
    items = [
        build_item("1"),
        build_item("2", clarification_reply=CLARIFICATION_REPLY),
        build_item("3").model_copy(update={"question": "실패 질문"}),
    ]
    collector = AnswerCollector(FakeAnswerService(answer_or_fail), NoopTraceRecorder())
    evaluator = AnswerEvaluator(FakeRagasMetrics(), FakeJudgeModel(), settings, [])

    run = await run_evaluation(
        items, collector, evaluator, build_meta(item_count=3), settings.max_concurrency
    )

    assert [item.item_id for item in run.items] == ["1", "2", "3"]
    assert run.items[1].clarification_turns == 1
    assert run.items[2].failure_reason == "답변 수집 실패(RuntimeError)"
    faithfulness = run.summary[MetricName.FAITHFULNESS]
    assert faithfulness.scored == 2
    assert faithfulness.unavailable == 1
    assert run.items[2].metrics[MetricName.QUALITY].state is ScoreState.UNAVAILABLE
    assert run.meta.item_count == 3
