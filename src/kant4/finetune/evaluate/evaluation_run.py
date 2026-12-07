from collections.abc import Sequence

from kant4.finetune.evaluate.answer_collection import AnswerCollector
from kant4.finetune.evaluate.evaluation_types import (
    EvaluationItem,
    EvaluationRun,
    RunMeta,
)
from kant4.finetune.evaluate.evaluator import AnswerEvaluator
from kant4.finetune.evaluate.run_report import build_evaluation_run


async def run_evaluation(
    items: Sequence[EvaluationItem],
    collector: AnswerCollector,
    evaluator: AnswerEvaluator,
    meta: RunMeta,
    max_concurrency: int,
) -> EvaluationRun:
    collected_answers = await collector.collect_answers(items, max_concurrency)
    item_evaluations = await evaluator.evaluate_answers(collected_answers)
    return build_evaluation_run(meta, item_evaluations, evaluator.metric_names)
