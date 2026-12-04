from typing import Annotated, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from kant4.model_client.transports.errors import ChatResponseFormatError
from kant4.model_client.transports.http_attempt import HttpAttemptFailedError
from kant4.model_client.transports.types import ChatReply, FinishReason

STOP_FINISH_REASON = "stop"
LENGTH_FINISH_REASON = "length"


def keep_only_plain_integer(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


class UsagePayload(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    prompt_tokens: int | None = None
    completion_tokens: int | None = None

    @field_validator("prompt_tokens", "completion_tokens", mode="before")
    @classmethod
    def convert_non_integer_to_none(cls, value: object) -> int | None:
        return keep_only_plain_integer(value)


class MessagePayload(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    content: Annotated[str, Field(strict=True, min_length=1)]


class ChoicePayload(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    message: MessagePayload
    finish_reason: str | None = None


class ChatResponsePayload(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    choices: list[ChoicePayload]
    usage: UsagePayload | None = None

    @field_validator("usage", mode="before")
    @classmethod
    def convert_non_object_usage_to_none(cls, value: object) -> object:
        if isinstance(value, dict):
            return cast(dict[str, object], value)
        return None


def build_format_failure(status_code: int, reason: str) -> HttpAttemptFailedError:
    return HttpAttemptFailedError(
        ChatResponseFormatError(
            f"생성 응답 형식이 맞지 않는다 ({reason}). 서버가 OpenAI 호환 "
            "/v1/chat/completions 응답을 주는지 확인한다"
        ),
        status_code,
        retryable=False,
    )


def read_chat_payload(content: bytes, status_code: int) -> ChatResponsePayload:
    try:
        return ChatResponsePayload.model_validate_json(content)
    except ValidationError as error:
        raise build_format_failure(status_code, "JSON 또는 필수 필드") from error


def convert_finish_reason(finish_reason: str | None, status_code: int) -> FinishReason:
    if finish_reason == STOP_FINISH_REASON:
        return "stop"
    if finish_reason == LENGTH_FINISH_REASON:
        return "length"
    raise build_format_failure(status_code, "finish_reason 이 stop · length 가 아니다")


def parse_chat_reply(content: bytes, status_code: int) -> ChatReply:
    payload = read_chat_payload(content, status_code)
    if not payload.choices:
        raise build_format_failure(status_code, "choices 가 비어 있다")
    first_choice = payload.choices[0]
    usage = payload.usage
    return ChatReply(
        text=first_choice.message.content,
        finish_reason=convert_finish_reason(first_choice.finish_reason, status_code),
        input_tokens=None if usage is None else usage.prompt_tokens,
        output_tokens=None if usage is None else usage.completion_tokens,
    )
