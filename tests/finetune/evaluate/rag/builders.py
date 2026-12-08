from collections.abc import Mapping

from kant4.finetune.evaluate.rag.evaluation_types import (
    CollectedAnswer,
    EvaluationItem,
    ItemEvaluation,
    MetricName,
    MetricScore,
    ScoreState,
)
from kant4.finetune.evaluate.rag.judge_output import JudgeOutput
from kant4.shared_model.types import (
    AnswerStatus,
    Chunk,
    Citation,
    ContextItem,
    ErrorCode,
    QueryMeta,
    QueryResponse,
    RetrievalMode,
)

REFERENCE_ANSWER = "자기주식 소각 예정일은 2024년 3월 15일이다."
CONTEXT_TEXT = "가나전자는 2024년 3월 15일에 자기주식을 소각한다."
ANSWER_TEXT = "소각 예정일은 2024년 3월 15일입니다."
QUESTION_TEXT = "자기주식 소각 예정일은 언제인가요?"
CLARIFICATION_REPLY = "가나전자입니다."


def build_item(
    item_id: str = "101", clarification_reply: str | None = None
) -> EvaluationItem:
    return EvaluationItem(
        item_id=item_id,
        company="가나전자",
        doc_type="주식소각결정",
        question=QUESTION_TEXT,
        reference_answer=REFERENCE_ANSWER,
        clarification_reply=clarification_reply,
    )


def build_context_item(number: int = 1, text: str = CONTEXT_TEXT) -> ContextItem:
    return ContextItem(
        source_id=f"S{number}",
        chunk=Chunk(
            chunk_id=f"chunk-{number}",
            doc_id="doc-1",
            source="가나전자_주식소각결정.md",
            pages=(number,),
            text=text,
        ),
    )


def build_response(
    status: AnswerStatus = AnswerStatus.ANSWERED,
    answer: str = ANSWER_TEXT,
    error_code: ErrorCode | None = None,
    request_id: str = "request-1",
) -> QueryResponse:
    citations = (
        [Citation(source_id="S1", book_id="doc-1", file_name="가나전자.md", page=1)]
        if status is AnswerStatus.ANSWERED
        else []
    )
    return QueryResponse(
        request_id=request_id,
        status=status,
        answer=answer,
        citations=citations,
        error_code=error_code,
        meta=QueryMeta(retrieval_mode=RetrievalMode.HYBRID),
    )


def build_collected(
    response: QueryResponse | None = None,
    final_context: list[ContextItem] | None = None,
    item: EvaluationItem | None = None,
    failure_reason: str | None = None,
) -> CollectedAnswer:
    return CollectedAnswer(
        item=item or build_item(),
        response=response,
        final_context=(
            [build_context_item()] if final_context is None else final_context
        ),
        failure_reason=failure_reason,
    )


def build_judge_output(
    *,
    numeric_applies: bool = True,
    content_applies: bool = False,
    c1: str = "pass",
    c2: str = "pass",
    c3: str = "pass",
    c4: str = "na",
    quality: int = 5,
) -> JudgeOutput:
    return JudgeOutput.model_validate(
        {
            "applicability": {
                "reason": "날짜를 묻는다",
                "numeric_metrics_apply": numeric_applies,
                "content_metric_applies": content_applies,
            },
            "c1": {"evidence": "지문 3월 15일", "verdict": c1},
            "c2": {"evidence": "기준일 일치", "verdict": c2},
            "c3": {"evidence": "지문에 있다", "verdict": c3},
            "c4": {"evidence": "내용 없음", "verdict": c4},
            "q": {"evidence": "간결하다", "score": quality},
        }
    )


def build_scored(value: float) -> MetricScore:
    return MetricScore(state=ScoreState.SCORED, value=value)


def build_item_evaluation(
    item_id: str, values: Mapping[MetricName, float | None]
) -> ItemEvaluation:
    metrics = {
        name: (
            build_scored(value)
            if value is not None
            else MetricScore(state=ScoreState.UNAVAILABLE, reason="실패")
        )
        for name, value in values.items()
    }
    return ItemEvaluation(item_id=item_id, question=QUESTION_TEXT, metrics=metrics)
