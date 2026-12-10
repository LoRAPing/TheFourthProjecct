import math
from dataclasses import dataclass

import pytest

from kant4.finetune.evaluate.rag.errors import RagasMetricCallError
from kant4.finetune.evaluate.rag.ragas_metrics import RagasMetricsClient, RagasMetricSet

CONTEXTS = ["[S1] 문서\n지문"]


@dataclass(frozen=True)
class FakeRagasResult:
    value: float


class FakeResponseMetric:
    def __init__(self, value: float = 0.75, error: Exception | None = None) -> None:
        self.value = value
        self.error = error
        self.inputs: dict[str, str | list[str]] = {}

    async def ascore(
        self, *, user_input: str, response: str, retrieved_contexts: list[str]
    ) -> FakeRagasResult:
        self.inputs = {
            "user_input": user_input,
            "response": response,
            "retrieved_contexts": retrieved_contexts,
        }
        if self.error is not None:
            raise self.error
        return FakeRagasResult(self.value)


class FakeQuestionResponseMetric:
    async def ascore(self, *, user_input: str, response: str) -> FakeRagasResult:
        return FakeRagasResult(0.5)


class FakeReferenceMetric:
    def __init__(self, value: float) -> None:
        self.value = value
        self.inputs: dict[str, str | list[str]] = {}

    async def ascore(
        self, *, user_input: str, reference: str, retrieved_contexts: list[str]
    ) -> FakeRagasResult:
        self.inputs = {
            "user_input": user_input,
            "reference": reference,
            "retrieved_contexts": retrieved_contexts,
        }
        return FakeRagasResult(self.value)


def build_client(
    faithfulness: FakeResponseMetric | None = None,
    with_relevancy: bool = True,
) -> tuple[RagasMetricsClient, FakeReferenceMetric, FakeReferenceMetric]:
    recall = FakeReferenceMetric(0.6)
    precision = FakeReferenceMetric(0.4)
    metric_set = RagasMetricSet(
        faithfulness=faithfulness or FakeResponseMetric(),
        context_recall=recall,
        context_precision=precision,
        answer_relevancy=FakeQuestionResponseMetric() if with_relevancy else None,
    )
    return RagasMetricsClient(metric_set), recall, precision


async def test_score_faithfulness_passes_inputs_and_returns_float_value() -> None:
    metric = FakeResponseMetric(0.75)
    client, _, _ = build_client(metric)

    value = await client.score_faithfulness(
        user_input="질문", response="답", retrieved_contexts=CONTEXTS
    )

    assert value == 0.75
    assert metric.inputs == {
        "user_input": "질문",
        "response": "답",
        "retrieved_contexts": CONTEXTS,
    }


async def test_score_context_metrics_pass_reference_and_contexts() -> None:
    client, recall, precision = build_client()

    recall_value = await client.score_context_recall(
        user_input="질문", reference="정답", retrieved_contexts=CONTEXTS
    )
    precision_value = await client.score_context_precision(
        user_input="질문", reference="정답", retrieved_contexts=CONTEXTS
    )

    assert (recall_value, precision_value) == (0.6, 0.4)
    assert recall.inputs["reference"] == "정답"
    assert precision.inputs["retrieved_contexts"] == CONTEXTS


async def test_score_answer_relevancy_returns_value() -> None:
    client, _, _ = build_client()

    assert await client.score_answer_relevancy(user_input="질문", response="답") == 0.5


async def test_score_answer_relevancy_fails_without_embedder_metric() -> None:
    client, _, _ = build_client(with_relevancy=False)

    with pytest.raises(RagasMetricCallError, match="임베더"):
        await client.score_answer_relevancy(user_input="질문", response="답")


async def test_score_faithfulness_wraps_library_errors_without_losing_cause() -> None:
    failing_metric = FakeResponseMetric(error=ValueError("boom"))
    client, _, _ = build_client(failing_metric)

    with pytest.raises(RagasMetricCallError, match="faithfulness") as error_info:
        await client.score_faithfulness(
            user_input="질문", response="답", retrieved_contexts=CONTEXTS
        )

    assert isinstance(error_info.value.__cause__, ValueError)


async def test_score_faithfulness_passes_nan_value_through() -> None:
    client, _, _ = build_client(FakeResponseMetric(value=float("nan")))
    nan_value = await client.score_faithfulness(
        user_input="질문", response="답", retrieved_contexts=CONTEXTS
    )

    assert math.isnan(nan_value)
