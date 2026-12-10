from pydantic import Field, field_validator

from kant4.shared_model.types import QueryRequest

QUESTION_MAX_LENGTH = 500


class FollowUpQueryRequest(QueryRequest):
    pending_question: str = Field(max_length=QUESTION_MAX_LENGTH)

    @field_validator("pending_question")
    @classmethod
    def reject_blank_pending_question(cls, pending_question: str) -> str:
        if not pending_question.strip():
            raise ValueError("빈 보류 질문은 허용하지 않는다")
        return pending_question


def read_pending_question_of(request: QueryRequest) -> str | None:
    if isinstance(request, FollowUpQueryRequest):
        return request.pending_question
    return None


def build_follow_up_search_text(pending_question: str, reply: str) -> str:
    return f"{pending_question.strip()} {reply.strip()}"
