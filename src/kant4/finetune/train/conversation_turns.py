import hashlib
from collections.abc import Sequence
from typing import TypedDict

from kant4.rag.prompting.instructions import COMPANY_NAME_CLARIFICATION_MESSAGE

from .jsonl_source import JsonValue, QaRecord, is_non_empty_text

CLARIFICATION_ASSISTANT_FIELD = "assistant"
CLARIFICATION_REPLY_FIELD = "user_reply"
CLARIFICATION_FIELDS = frozenset(
    {CLARIFICATION_ASSISTANT_FIELD, CLARIFICATION_REPLY_FIELD}
)


class ConversationTurnCounts(TypedDict):
    three_turn_rows: int
    five_turn_rows: int


def compute_clarification_message_sha256() -> str:
    return hashlib.sha256(
        COMPANY_NAME_CLARIFICATION_MESSAGE.encode("utf-8")
    ).hexdigest()


def find_clarification_problem(clarification: JsonValue) -> str | None:
    if clarification is None:
        return None
    if not isinstance(clarification, dict) or clarification.keys() != (
        CLARIFICATION_FIELDS
    ):
        return (
            "clarification 은 null 이거나 "
            "assistant·user_reply 두 키만 가진 객체여야 한다"
        )
    if not all(
        is_non_empty_text(clarification[field_name])
        for field_name in CLARIFICATION_FIELDS
    ):
        return (
            "clarification 의 assistant·user_reply 는 비어 있지 않은 문자열이어야 한다"
        )
    if clarification[CLARIFICATION_ASSISTANT_FIELD] != (
        COMPANY_NAME_CLARIFICATION_MESSAGE
    ):
        return (
            "clarification.assistant 가 고정 되묻기 문구"
            "(COMPANY_NAME_CLARIFICATION_MESSAGE)와 다르다"
        )
    return None


def read_clarification_reply(clarification: JsonValue) -> str | None:
    problem = find_clarification_problem(clarification)
    if problem is not None:
        raise ValueError(
            f"되묻기 대화를 조립할 수 없다({problem}). "
            "데이터 준비를 통과한 행만 넘긴다."
        )
    if isinstance(clarification, dict):
        return str(clarification[CLARIFICATION_REPLY_FIELD])
    return None


def count_conversation_turns(records: Sequence[QaRecord]) -> ConversationTurnCounts:
    five_turn_rows = sum(
        read_clarification_reply(record.clarification) is not None for record in records
    )
    return ConversationTurnCounts(
        three_turn_rows=len(records) - five_turn_rows, five_turn_rows=five_turn_rows
    )
