from datetime import datetime
from enum import StrEnum
from typing import Self

from pydantic import Field, model_validator

from kant4.shared_model.types import AnswerStatus, ContextItem, QueryResponse
from kant4.shared_model.types.base import ContractModel


class ScoreState(StrEnum):
    SCORED = "scored"
    NOT_APPLICABLE = "not_applicable"
    UNAVAILABLE = "unavailable"


class MetricName(StrEnum):
    FAITHFULNESS = "faithfulness"
    ANSWER_RELEVANCY = "answer_relevancy"
    CONTEXT_RECALL = "context_recall"
    CONTEXT_PRECISION = "context_precision"
    NUMBER_MATCH = "c1"
    BASIS_MATCH = "c2"
    GROUNDEDNESS = "c3"
    CONTENT_MATCH = "c4"
    QUALITY = "q"


class RunLabel(StrEnum):
    BASE = "base"
    TUNED = "tuned"


class EvaluationSplit(StrEnum):
    DEV = "dev"
    TEST = "test"


class MetricScore(ContractModel):
    state: ScoreState
    value: float | None = None
    reason: str | None = None

    @model_validator(mode="after")
    def ensure_value_matches_state(self) -> Self:
        if (self.state is ScoreState.SCORED) != (self.value is not None):
            raise ValueError("value 는 state=scored 일 때만, 그리고 반드시 가진다")
        return self


class EvaluationItem(ContractModel):
    item_id: str = Field(min_length=1)
    company: str | None = None
    doc_type: str | None = None
    question: str = Field(min_length=1)
    reference_answer: str = Field(min_length=1)
    clarification_reply: str | None = None


class CollectedAnswer(ContractModel):
    item: EvaluationItem
    response: QueryResponse | None = None
    final_context: list[ContextItem] = Field(default_factory=list[ContextItem])
    clarification_turns: int = Field(default=0, ge=0)
    failure_reason: str | None = None


class ItemEvaluation(ContractModel):
    item_id: str
    company: str | None = None
    doc_type: str | None = None
    question: str
    answer: str | None = None
    answer_status: AnswerStatus | None = None
    request_id: str | None = None
    clarification_turns: int = Field(default=0, ge=0)
    context_chunk_ids: list[str] = Field(default_factory=list[str])
    failure_reason: str | None = None
    metrics: dict[MetricName, MetricScore]


class MetricSummary(ContractModel):
    scored: int = Field(ge=0)
    not_applicable: int = Field(ge=0)
    unavailable: int = Field(ge=0)
    mean: float | None = None


class RunMeta(ContractModel):
    run_name: str = Field(min_length=1)
    run_label: RunLabel
    split: EvaluationSplit
    dataset_file_name: str
    item_count: int = Field(ge=0)
    generation_model_name: str
    base_model_id: str | None = None
    adapter_commit_sha: str | None = None
    prompt_version: str
    retrieval_mode: str
    retrieval_count: int = Field(ge=1)
    evaluation_model_name: str
    ragas_extra_metrics: list[str] = Field(default_factory=list[str])
    created_at: datetime


class EvaluationRun(ContractModel):
    meta: RunMeta
    summary: dict[MetricName, MetricSummary]
    items: list[ItemEvaluation]


class MetricComparison(ContractModel):
    paired_count: int = Field(ge=0)
    base_mean: float | None = None
    tuned_mean: float | None = None
    delta: float | None = None


class RunComparison(ContractModel):
    base_meta: RunMeta
    tuned_meta: RunMeta
    item_count: int = Field(ge=0)
    metrics: dict[MetricName, MetricComparison]
