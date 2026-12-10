import json
import logging
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from kant4.finetune.evaluate.judge_prompt import (
    AnswerToJudge,
    build_judge_model_input,
)
from kant4.finetune.evaluate.judge_prompt_text import (
    BASIS_MATCH_KEY,
    CONTENT_MATCH_KEY,
    GROUNDING_KEY,
    MAX_QUALITY_SCORE,
    MIN_QUALITY_SCORE,
    NUMERIC_MATCH_KEY,
    QUALITY_KEY,
)
from kant4.model_client.transports import ChatResponseFormatError
from kant4.shared_model.interfaces import Judge
from kant4.shared_model.types import GenConfig, ModelInput, ModelRef, ModelResponse

JUDGE_ACTION = "judge_answer"
FENCED_JSON_PATTERN = re.compile(
    r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE
)

logger = logging.getLogger(__name__)

CriterionVerdict = Literal["pass", "fail", "na"]
JudgingFailureKind = Literal[
    "empty_reply", "json_invalid", "schema_invalid", "reply_unusable"
]
JudgingResponseStatus = Literal["completed", "truncated", "unusable"]


class CriterionJudgement(BaseModel):
    model_config = ConfigDict(frozen=True)

    evidence: str
    verdict: CriterionVerdict
    reason: str


class QualityJudgement(BaseModel):
    model_config = ConfigDict(frozen=True)

    evidence: str
    score: int = Field(ge=MIN_QUALITY_SCORE, le=MAX_QUALITY_SCORE)


class AnswerJudgement(BaseModel):
    model_config = ConfigDict(frozen=True, populate_by_name=True)

    numeric_match: CriterionJudgement = Field(alias=NUMERIC_MATCH_KEY)
    basis_match: CriterionJudgement = Field(alias=BASIS_MATCH_KEY)
    grounding: CriterionJudgement = Field(alias=GROUNDING_KEY)
    content_match: CriterionJudgement = Field(alias=CONTENT_MATCH_KEY)
    quality: QualityJudgement = Field(alias=QUALITY_KEY)


class JudgingFailure(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: JudgingFailureKind
    detail: str


class JudgingOutcome(BaseModel):
    model_config = ConfigDict(frozen=True)

    record_id: str
    judge_model: ModelRef
    prompt_version: str
    input_hash: str
    response_status: JudgingResponseStatus
    raw_text: str
    judgement: AnswerJudgement | None
    failure: JudgingFailure | None


def extract_json_text(reply_text: str) -> str:
    fenced_block = FENCED_JSON_PATTERN.search(reply_text)
    if fenced_block is None:
        return reply_text.strip()
    return fenced_block.group(1)


def describe_validation_error(error: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in detail['loc'])}: {detail['msg']}"
        for detail in error.errors(include_url=False, include_input=False)
    )


def parse_answer_judgement(reply_text: str) -> AnswerJudgement | JudgingFailure:
    json_text = extract_json_text(reply_text)
    if not json_text:
        return JudgingFailure(kind="empty_reply", detail="채점 응답이 비어 있다")
    try:
        parsed_value: object = json.loads(json_text)
    except json.JSONDecodeError as error:
        return JudgingFailure(
            kind="json_invalid",
            detail=f"{error.msg} (줄 {error.lineno}, 열 {error.colno})",
        )
    try:
        return AnswerJudgement.model_validate(parsed_value)
    except ValidationError as error:
        return JudgingFailure(
            kind="schema_invalid", detail=describe_validation_error(error)
        )


def build_judging_outcome(
    answer: AnswerToJudge,
    judge_model: ModelRef,
    model_input: ModelInput,
    response: ModelResponse,
) -> JudgingOutcome:
    parsed = parse_answer_judgement(response.text)
    failure = parsed if isinstance(parsed, JudgingFailure) else None
    if failure is not None:
        logger.warning(
            "%s 응답 해석 실패: record_id=%s kind=%s status=%s",
            JUDGE_ACTION,
            answer.record_id,
            failure.kind,
            response.status,
        )
    return JudgingOutcome(
        record_id=answer.record_id,
        judge_model=judge_model,
        prompt_version=model_input.prompt_version,
        input_hash=model_input.input_hash,
        response_status=response.status,
        raw_text=response.text,
        judgement=parsed if isinstance(parsed, AnswerJudgement) else None,
        failure=failure,
    )


def build_unusable_reply_outcome(
    answer: AnswerToJudge,
    judge_model: ModelRef,
    model_input: ModelInput,
    error: ChatResponseFormatError,
) -> JudgingOutcome:
    logger.warning(
        "%s 응답 사용 불가: record_id=%s error=%s",
        JUDGE_ACTION,
        answer.record_id,
        type(error).__name__,
    )
    return JudgingOutcome(
        record_id=answer.record_id,
        judge_model=judge_model,
        prompt_version=model_input.prompt_version,
        input_hash=model_input.input_hash,
        response_status="unusable",
        raw_text="",
        judgement=None,
        failure=JudgingFailure(
            kind="reply_unusable", detail=f"{type(error).__name__}: {error.message}"
        ),
    )


async def judge_answer(
    judge: Judge,
    answer: AnswerToJudge,
    metrics_document: str,
    gen_config: GenConfig,
) -> JudgingOutcome:
    model_input = build_judge_model_input(answer, metrics_document)
    try:
        response = await judge.request_judgement(model_input, gen_config)
    except ChatResponseFormatError as error:
        return build_unusable_reply_outcome(answer, judge.model_ref, model_input, error)
    return build_judging_outcome(answer, judge.model_ref, model_input, response)
