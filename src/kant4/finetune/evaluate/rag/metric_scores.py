import math
from collections.abc import Iterable

from kant4.finetune.evaluate.rag.evaluation_types import (
    MetricName,
    MetricScore,
    ScoreState,
)

REASON_MAX_LENGTH = 300
UNIT_INTERVAL_MIN = 0.0
UNIT_INTERVAL_MAX = 1.0
ELLIPSIS = "…"


def shorten_reason(text: str) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= REASON_MAX_LENGTH:
        return collapsed
    return collapsed[: REASON_MAX_LENGTH - len(ELLIPSIS)] + ELLIPSIS


def build_scored_metric(value: float, reason: str | None = None) -> MetricScore:
    return MetricScore(
        state=ScoreState.SCORED,
        value=value,
        reason=None if reason is None else shorten_reason(reason),
    )


def build_unavailable_metric(reason: str) -> MetricScore:
    return MetricScore(state=ScoreState.UNAVAILABLE, reason=shorten_reason(reason))


def build_not_applicable_metric(reason: str) -> MetricScore:
    return MetricScore(state=ScoreState.NOT_APPLICABLE, reason=shorten_reason(reason))


def build_unavailable_metrics(
    names: Iterable[MetricName], reason: str
) -> dict[MetricName, MetricScore]:
    return {name: build_unavailable_metric(reason) for name in names}


def convert_unit_interval_value_to_metric(value: float) -> MetricScore:
    if math.isnan(value) or not UNIT_INTERVAL_MIN <= value <= UNIT_INTERVAL_MAX:
        return build_unavailable_metric("지표가 유효한 값을 내지 못했다")
    return build_scored_metric(float(value))
