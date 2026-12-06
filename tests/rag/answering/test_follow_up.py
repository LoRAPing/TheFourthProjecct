import pytest
from pydantic import ValidationError

from kant4.rag.answering import FollowUpQueryRequest
from kant4.rag.answering.follow_up import (
    build_follow_up_search_text,
    read_pending_question_of,
)
from kant4.shared_model.types import QueryRequest, RetrievalMode

SESSION_ID = "session-0001"


def build_follow_up(**overrides: object) -> FollowUpQueryRequest:
    fields: dict[str, object] = {
        "question": "삼성전자요",
        "session_id": SESSION_ID,
        "retrieval_mode": RetrievalMode.NAIVE,
        "pending_question": "매출액은 얼마인가요?",
    }
    fields.update(overrides)
    return FollowUpQueryRequest.model_validate(fields)


def test_follow_up_request_is_a_query_request_with_a_pending_question() -> None:
    follow_up = build_follow_up()
    assert isinstance(follow_up, QueryRequest)
    assert read_pending_question_of(follow_up) == "매출액은 얼마인가요?"


def test_plain_query_request_has_no_pending_question() -> None:
    assert read_pending_question_of(QueryRequest(question="질문")) is None


@pytest.mark.parametrize("pending_question", ["", "   ", "가" * 501])
def test_follow_up_request_rejects_unusable_pending_question(
    pending_question: str,
) -> None:
    with pytest.raises(ValidationError):
        build_follow_up(pending_question=pending_question)


def test_follow_up_request_still_applies_the_query_request_rules() -> None:
    with pytest.raises(ValidationError):
        build_follow_up(question="  ")


def test_follow_up_search_text_joins_pending_question_and_reply() -> None:
    assert (
        build_follow_up_search_text(" 매출액은 얼마인가요? ", " 삼성전자요 ")
        == "매출액은 얼마인가요? 삼성전자요"
    )
