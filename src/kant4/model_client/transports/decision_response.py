from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from kant4.model_client.transports.chat_response import keep_only_plain_integer
from kant4.model_client.transports.errors import DecisionResponseFormatError
from kant4.model_client.transports.http_attempt import HttpAttemptFailedError
from kant4.model_client.transports.types import DecisionReply

NOUL_ANSWER_TYPE = "noul"
REFUSAL_ANSWER_TYPE = "refusal"
MIN_PROBABILITY = 0.0
MAX_PROBABILITY = 1.0


class DecisionUsagePayload(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    input_tokens: int | None = None
    output_tokens: int | None = None

    @field_validator("input_tokens", "output_tokens", mode="before")
    @classmethod
    def convert_non_integer_to_none(cls, value: object) -> int | None:
        return keep_only_plain_integer(value)


class DecisionAnswerPayload(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    type: str | None = None
    noul: object = None


class DecisionResponsePayload(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    answers: dict[str, DecisionAnswerPayload]
    usage: DecisionUsagePayload | None = None

    @field_validator("usage", mode="before")
    @classmethod
    def convert_non_object_usage_to_none(cls, value: object) -> object:
        return value if isinstance(value, dict) else None


def build_decision_format_failure(
    status_code: int, reason: str
) -> HttpAttemptFailedError:
    return HttpAttemptFailedError(
        DecisionResponseFormatError(
            f"결정 응답 형식이 맞지 않는다 ({reason}). 서버가 /decisions 규격의 "
            "answers 를 주는지 확인한다"
        ),
        status_code,
        retryable=False,
    )


def read_decision_payload(content: bytes, status_code: int) -> DecisionResponsePayload:
    try:
        return DecisionResponsePayload.model_validate_json(content)
    except ValidationError as error:
        raise build_decision_format_failure(
            status_code, "JSON 또는 필수 필드"
        ) from error


def read_yes_probability(answer: DecisionAnswerPayload, status_code: int) -> float:
    if answer.type == REFUSAL_ANSWER_TYPE:
        raise build_decision_format_failure(status_code, "모델이 판정을 거부했다")
    noul_value = answer.noul
    if answer.type != NOUL_ANSWER_TYPE or isinstance(noul_value, bool):
        raise build_decision_format_failure(status_code, "noul 답이 아니다")
    if not isinstance(noul_value, int | float):
        raise build_decision_format_failure(status_code, "noul 값이 숫자가 아니다")
    if not MIN_PROBABILITY <= noul_value <= MAX_PROBABILITY:
        raise build_decision_format_failure(status_code, "noul 값이 0~1 이 아니다")
    return float(noul_value)


def parse_decision_reply(
    content: bytes, status_code: int, question_key: str
) -> DecisionReply:
    payload = read_decision_payload(content, status_code)
    answer = payload.answers.get(question_key)
    if answer is None:
        raise build_decision_format_failure(status_code, "요청한 질문의 답이 없다")
    usage = payload.usage
    return DecisionReply(
        yes_probability=read_yes_probability(answer, status_code),
        input_tokens=None if usage is None else usage.input_tokens,
        output_tokens=None if usage is None else usage.output_tokens,
    )
