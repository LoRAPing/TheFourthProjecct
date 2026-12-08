import asyncio
import logging
import math
from collections.abc import Awaitable, Sequence

from kant4.finetune.evaluate.rag.concurrency import map_with_limit
from kant4.finetune.evaluate.rag.errors import (
    JudgeCallFailedError,
    RagasMetricCallError,
)
from kant4.finetune.evaluate.rag.evaluation_types import (
    CollectedAnswer,
    ItemEvaluation,
    MetricName,
    MetricScore,
)
from kant4.finetune.evaluate.rag.judge import JudgeModel, JudgeRequest
from kant4.finetune.evaluate.rag.judge_scores import convert_judge_output_to_metrics
from kant4.finetune.evaluate.rag.metric_scores import (
    build_not_applicable_metric,
    build_unavailable_metric,
    build_unavailable_metrics,
    convert_unit_interval_value_to_metric,
)
from kant4.finetune.evaluate.rag.ragas_metrics import RagasMetrics
from kant4.rag.prompting.answer_prompt import render_context_block
from kant4.shared_model.types import AnswerStatus, QueryResponse
from kant4.util import EvaluationSettings, RagasExtraMetric

logger = logging.getLogger(__name__)

RAGAS_TIMEOUT_MULTIPLIER = 4
EVALUATE_ITEM_ACTION = "evaluate_item"
RAGAS_EXTRA_METRIC_NAMES: dict[RagasExtraMetric, MetricName] = {
    RagasExtraMetric.ANSWER_RELEVANCY: MetricName.ANSWER_RELEVANCY,
    RagasExtraMetric.CONTEXT_RECALL: MetricName.CONTEXT_RECALL,
    RagasExtraMetric.CONTEXT_PRECISION: MetricName.CONTEXT_PRECISION,
}
JUDGE_METRIC_NAMES = (
    MetricName.NUMBER_MATCH,
    MetricName.BASIS_MATCH,
    MetricName.GROUNDEDNESS,
    MetricName.CONTENT_MATCH,
    MetricName.QUALITY,
)
NO_CONTEXT_REASON = "평가할 final_context 가 비어 있다"
NOT_ANSWERED_REASON = "사실 주장을 하지 않는 응답(되묻기·보류)"
NO_CLAIM_REASON = "답변에서 검증할 사실 주장을 찾지 못했다"
UNFINISHED_CLARIFICATION_REASON = "되묻기가 끝나지 않아 채점할 답변이 없다"


def select_extra_metric_names(
    settings: EvaluationSettings, *, has_embedder: bool
) -> list[MetricName]:
    return [
        RAGAS_EXTRA_METRIC_NAMES[extra_metric]
        for extra_metric in RagasExtraMetric
        if extra_metric in settings.ragas_extra
        and (has_embedder or extra_metric is not RagasExtraMetric.ANSWER_RELEVANCY)
    ]


def render_final_context(collected: CollectedAnswer) -> list[str]:
    return [render_context_block(item) for item in collected.final_context]


class AnswerEvaluator:
    def __init__(
        self,
        ragas: RagasMetrics,
        judge: JudgeModel,
        settings: EvaluationSettings,
        extra_metric_names: Sequence[MetricName],
    ) -> None:
        self._ragas = ragas
        self._judge = judge
        self._settings = settings
        self._extra_metric_names = list(extra_metric_names)
        self._ragas_metric_names = [MetricName.FAITHFULNESS, *extra_metric_names]

    @property
    def extra_metric_names(self) -> list[MetricName]:
        return list(self._extra_metric_names)

    @property
    def metric_names(self) -> list[MetricName]:
        return [*self._ragas_metric_names, *JUDGE_METRIC_NAMES]

    async def evaluate_answers(
        self, collected_answers: Sequence[CollectedAnswer]
    ) -> list[ItemEvaluation]:
        return await map_with_limit(
            collected_answers,
            self._settings.max_concurrency,
            self.evaluate_answer_safely,
        )

    async def evaluate_answer_safely(
        self, collected: CollectedAnswer
    ) -> ItemEvaluation:
        try:
            metrics = await self._score_all_metrics(collected)
        except Exception as error:
            logger.warning(
                "문항 평가 실패 action=%s error=%s",
                EVALUATE_ITEM_ACTION,
                type(error).__name__,
            )
            metrics = build_unavailable_metrics(
                self.metric_names, f"평가 중 예기치 못한 오류({type(error).__name__})"
            )
        return build_item_evaluation(collected, metrics)

    async def _score_all_metrics(
        self, collected: CollectedAnswer
    ) -> dict[MetricName, MetricScore]:
        response = collected.response
        if collected.failure_reason is not None or response is None:
            reason = collected.failure_reason or "답변이 없다"
            return build_unavailable_metrics(self.metric_names, reason)
        if response.status is AnswerStatus.ERROR:
            error_code = response.error_code.value if response.error_code else "unknown"
            return build_unavailable_metrics(
                self.metric_names, f"서비스 오류({error_code})로 채점할 답변이 없다"
            )
        ragas_scores, judge_scores = await asyncio.gather(
            self._score_ragas_metrics(collected, response),
            self._score_judge_metrics(collected, response),
        )
        return {**ragas_scores, **judge_scores}

    async def _score_ragas_metrics(
        self, collected: CollectedAnswer, response: QueryResponse
    ) -> dict[MetricName, MetricScore]:
        if response.status is not AnswerStatus.ANSWERED:
            return {
                name: build_not_applicable_metric(NOT_ANSWERED_REASON)
                for name in self._ragas_metric_names
            }
        contexts = render_final_context(collected)
        if not contexts:
            return build_unavailable_metrics(
                self._ragas_metric_names, NO_CONTEXT_REASON
            )
        scores = await asyncio.gather(
            *(
                self._score_ragas_metric(name, collected, response, contexts)
                for name in self._ragas_metric_names
            )
        )
        return dict(zip(self._ragas_metric_names, scores, strict=True))

    def _start_ragas_call(
        self,
        name: MetricName,
        collected: CollectedAnswer,
        response: QueryResponse,
        contexts: list[str],
    ) -> Awaitable[float]:
        question = collected.item.question
        reference = collected.item.reference_answer
        if name is MetricName.FAITHFULNESS:
            return self._ragas.score_faithfulness(
                user_input=question,
                response=response.answer,
                retrieved_contexts=contexts,
            )
        if name is MetricName.ANSWER_RELEVANCY:
            return self._ragas.score_answer_relevancy(
                user_input=question, response=response.answer
            )
        if name is MetricName.CONTEXT_RECALL:
            return self._ragas.score_context_recall(
                user_input=question, reference=reference, retrieved_contexts=contexts
            )
        return self._ragas.score_context_precision(
            user_input=question, reference=reference, retrieved_contexts=contexts
        )

    async def _score_ragas_metric(
        self,
        name: MetricName,
        collected: CollectedAnswer,
        response: QueryResponse,
        contexts: list[str],
    ) -> MetricScore:
        try:
            value = await asyncio.wait_for(
                self._start_ragas_call(name, collected, response, contexts),
                self._settings.timeout_seconds * RAGAS_TIMEOUT_MULTIPLIER,
            )
        except (RagasMetricCallError, TimeoutError) as error:
            return build_unavailable_metric(
                f"{name.value} 계산 실패({type(error).__name__})"
            )
        if math.isnan(value) and name is MetricName.FAITHFULNESS:
            return build_not_applicable_metric(NO_CLAIM_REASON)
        return convert_unit_interval_value_to_metric(value)

    async def _score_judge_metrics(
        self, collected: CollectedAnswer, response: QueryResponse
    ) -> dict[MetricName, MetricScore]:
        if response.status is AnswerStatus.NEEDS_CLARIFICATION:
            return build_unavailable_metrics(
                JUDGE_METRIC_NAMES, UNFINISHED_CLARIFICATION_REASON
            )
        request = JudgeRequest(
            question=collected.item.question,
            context_blocks=render_final_context(collected),
            reference_answer=collected.item.reference_answer,
            answer=response.answer,
            answer_status=response.status.value,
        )
        try:
            output = await self._judge.judge_answer(request)
        except JudgeCallFailedError as error:
            return build_unavailable_metrics(JUDGE_METRIC_NAMES, str(error))
        return convert_judge_output_to_metrics(output)


def build_item_evaluation(
    collected: CollectedAnswer, metrics: dict[MetricName, MetricScore]
) -> ItemEvaluation:
    response = collected.response
    return ItemEvaluation(
        item_id=collected.item.item_id,
        company=collected.item.company,
        doc_type=collected.item.doc_type,
        question=collected.item.question,
        answer=None if response is None else response.answer,
        answer_status=None if response is None else response.status,
        request_id=None if response is None else response.request_id,
        clarification_turns=collected.clarification_turns,
        context_chunk_ids=[item.chunk.chunk_id for item in collected.final_context],
        failure_reason=collected.failure_reason,
        metrics=metrics,
    )
