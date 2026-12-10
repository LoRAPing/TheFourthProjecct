from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from kant4.finetune.evaluate.rag.errors import RagasMetricCallError
from kant4.shared_model.interfaces import Embedder
from kant4.util import EvaluationSettings

if TYPE_CHECKING:
    from openai import AsyncOpenAI
    from ragas.embeddings.base import BaseRagasEmbedding

logger = logging.getLogger(__name__)

RAGAS_REASONING_EFFORT = "none"
RAGAS_MAX_RETRIES = 1
ANSWER_RELEVANCY_STRICTNESS = 3
CALL_RAGAS_ACTION = "call_ragas_metric"


class RagasResult(Protocol):
    @property
    def value(self) -> float: ...


class ResponseScoringMetric(Protocol):
    async def ascore(
        self, *, user_input: str, response: str, retrieved_contexts: list[str]
    ) -> RagasResult: ...


class QuestionResponseScoringMetric(Protocol):
    async def ascore(self, *, user_input: str, response: str) -> RagasResult: ...


class ReferenceScoringMetric(Protocol):
    async def ascore(
        self, *, user_input: str, reference: str, retrieved_contexts: list[str]
    ) -> RagasResult: ...


class RagasMetrics(Protocol):
    async def score_faithfulness(
        self, *, user_input: str, response: str, retrieved_contexts: Sequence[str]
    ) -> float: ...

    async def score_answer_relevancy(
        self, *, user_input: str, response: str
    ) -> float: ...

    async def score_context_recall(
        self, *, user_input: str, reference: str, retrieved_contexts: Sequence[str]
    ) -> float: ...

    async def score_context_precision(
        self, *, user_input: str, reference: str, retrieved_contexts: Sequence[str]
    ) -> float: ...


@dataclass(frozen=True)
class RagasMetricSet:
    faithfulness: ResponseScoringMetric
    context_recall: ReferenceScoringMetric
    context_precision: ReferenceScoringMetric
    answer_relevancy: QuestionResponseScoringMetric | None = None


def build_query_embeddings(embedder: Embedder) -> BaseRagasEmbedding:
    from ragas.embeddings.base import BaseRagasEmbedding

    class QueryEmbeddings(BaseRagasEmbedding):
        def embed_text(self, text: str, **kwargs: str) -> list[float]:
            return embedder.embed_query(text)

        async def aembed_text(self, text: str, **kwargs: str) -> list[float]:
            return await asyncio.to_thread(embedder.embed_query, text)

    return QueryEmbeddings()


def build_ragas_metric_set(
    client: AsyncOpenAI, settings: EvaluationSettings, embedder: Embedder | None
) -> RagasMetricSet:
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )

    llm = llm_factory(
        settings.model_name,
        client=client,
        reasoning_effort=RAGAS_REASONING_EFFORT,
        max_tokens=settings.max_tokens,
        max_retries=RAGAS_MAX_RETRIES,
    )
    answer_relevancy = None
    if embedder is not None:
        answer_relevancy = AnswerRelevancy(
            llm=llm,
            embeddings=build_query_embeddings(embedder),
            strictness=ANSWER_RELEVANCY_STRICTNESS,
        )
    return RagasMetricSet(
        faithfulness=Faithfulness(llm=llm),
        context_recall=ContextRecall(llm=llm),
        context_precision=ContextPrecision(llm=llm),
        answer_relevancy=answer_relevancy,
    )


async def read_ragas_value(metric_name: str, call: Awaitable[RagasResult]) -> float:
    try:
        return float((await call).value)
    except Exception as error:
        logger.warning(
            "RAGAS 지표 계산 실패 action=%s metric=%s error=%s",
            CALL_RAGAS_ACTION,
            metric_name,
            type(error).__name__,
        )
        raise RagasMetricCallError(
            f"RAGAS {metric_name} 계산 실패({type(error).__name__})"
        ) from error


class RagasMetricsClient:
    def __init__(self, metric_set: RagasMetricSet) -> None:
        self._metric_set = metric_set

    async def score_faithfulness(
        self, *, user_input: str, response: str, retrieved_contexts: Sequence[str]
    ) -> float:
        return await read_ragas_value(
            "faithfulness",
            self._metric_set.faithfulness.ascore(
                user_input=user_input,
                response=response,
                retrieved_contexts=list(retrieved_contexts),
            ),
        )

    async def score_answer_relevancy(self, *, user_input: str, response: str) -> float:
        metric = self._metric_set.answer_relevancy
        if metric is None:
            raise RagasMetricCallError("answer_relevancy 는 임베더 없이 쓸 수 없다")
        return await read_ragas_value(
            "answer_relevancy",
            metric.ascore(user_input=user_input, response=response),
        )

    async def score_context_recall(
        self, *, user_input: str, reference: str, retrieved_contexts: Sequence[str]
    ) -> float:
        return await read_ragas_value(
            "context_recall",
            self._metric_set.context_recall.ascore(
                user_input=user_input,
                reference=reference,
                retrieved_contexts=list(retrieved_contexts),
            ),
        )

    async def score_context_precision(
        self, *, user_input: str, reference: str, retrieved_contexts: Sequence[str]
    ) -> float:
        return await read_ragas_value(
            "context_precision",
            self._metric_set.context_precision.ascore(
                user_input=user_input,
                reference=reference,
                retrieved_contexts=list(retrieved_contexts),
            ),
        )
