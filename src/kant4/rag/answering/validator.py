from collections.abc import Collection
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from kant4.shared_model.errors import OutputInvalidError
from kant4.shared_model.types import AnswerStatus


class ValidatedAnswer(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    status: AnswerStatus
    answer: str = Field(min_length=1)
    source_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def ensure_fields_agree_with_status(self) -> Self:
        if self.status is AnswerStatus.ERROR:
            raise ValueError("status 는 error 를 고를 수 없다")
        if self.status is AnswerStatus.NEEDS_CLARIFICATION:
            raise ValueError("status 는 needs_clarification 을 고를 수 없다")
        if self.status is AnswerStatus.ANSWERED and not self.source_ids:
            raise ValueError("answered 는 source_ids 를 1개 이상 가져야 한다")
        if len(set(self.source_ids)) != len(self.source_ids):
            raise ValueError("source_ids 에 중복이 있다")
        return self


def summarize_validation_error(error: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in detail['loc']) or '(전체)'}: {detail['type']}"
        for detail in error.errors(include_input=False)
    )


class AnswerValidator:
    def validate_model_output(
        self, text: str, source_ids_in_context: Collection[str]
    ) -> ValidatedAnswer:
        try:
            validated_answer = ValidatedAnswer.model_validate_json(text)
        except ValidationError as error:
            raise OutputInvalidError(
                f"모델 출력이 형식을 어겼다 ({summarize_validation_error(error)})"
            ) from None
        unknown_source_ids = [
            source_id
            for source_id in validated_answer.source_ids
            if source_id not in source_ids_in_context
        ]
        if unknown_source_ids:
            raise OutputInvalidError(
                f"이번 문맥에 없는 source_id: {', '.join(unknown_source_ids)}"
            )
        return validated_answer
