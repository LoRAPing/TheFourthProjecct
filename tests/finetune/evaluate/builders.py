import json

from kant4.finetune.evaluate.judge_prompt import AnswerToJudge

SAMPLE_METRICS_DOCUMENT = "# 지표 문서\n\nC1 수치 일치 기준 표식"
SAMPLE_RECORD_ID = "dev-0001"
SAMPLE_QUESTION = "2023년 연결 기준 매출액은 얼마인가?"
SAMPLE_PASSAGE = "연결 매출액은 1조 2,345억원이다."
SAMPLE_REFERENCE_ANSWER = "1조 2,345억원"
SAMPLE_MODEL_ANSWER = "연결 기준 매출액은 1조 2,345억원입니다."
SAMPLE_CLARIFICATION_REPLY = "기아차 거요."


def build_answer_to_judge(
    model_answer: str = SAMPLE_MODEL_ANSWER, clarification_reply: str | None = None
) -> AnswerToJudge:
    return AnswerToJudge(
        record_id=SAMPLE_RECORD_ID,
        question=SAMPLE_QUESTION,
        clarification_reply=clarification_reply,
        passage=SAMPLE_PASSAGE,
        reference_answer=SAMPLE_REFERENCE_ANSWER,
        model_answer=model_answer,
    )


def build_criterion_payload(verdict: object = "pass") -> dict[str, object]:
    return {"evidence": "지문 구절과 답변 구절", "verdict": verdict, "reason": "일치"}


def build_judgement_payload(
    numeric_verdict: object = "pass", quality_score: object = 5
) -> dict[str, object]:
    return {
        "C1": build_criterion_payload(numeric_verdict),
        "C2": build_criterion_payload(),
        "C3": build_criterion_payload(),
        "C4": build_criterion_payload("na"),
        "Q": {"evidence": "정확하고 간결하다", "score": quality_score},
    }


def build_judgement_reply_text(
    numeric_verdict: object = "pass", quality_score: object = 5
) -> str:
    return json.dumps(
        build_judgement_payload(numeric_verdict, quality_score), ensure_ascii=False
    )
