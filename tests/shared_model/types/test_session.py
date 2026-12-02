from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from kant4.shared_model.types import (
    AnswerStatus,
    RetrievalMode,
    SessionInfo,
    SessionTurn,
)
from tests.shared_model.factories import build_citation

ASKED_AT = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
LAST_ACTIVE_AT = datetime(2026, 12, 1, 9, 5, tzinfo=UTC)
TURN_COUNT = 2


def build_session_turn() -> SessionTurn:
    return SessionTurn(
        request_id="request-1",
        asked_at=ASKED_AT,
        question="질문",
        retrieval_mode=RetrievalMode.NAIVE,
        status=AnswerStatus.ANSWERED,
        answer="답변",
        citations=[build_citation()],
    )


def build_session_info(turn_count: int, turns: list[SessionTurn]) -> SessionInfo:
    return SessionInfo(
        session_id="session-0001",
        created_at=ASKED_AT,
        last_active_at=LAST_ACTIVE_AT,
        turn_count=turn_count,
        turns=turns,
    )


def test_session_turn_defaults_citations_to_empty() -> None:
    turn = SessionTurn(
        request_id="request-1",
        asked_at=ASKED_AT,
        question="질문",
        retrieval_mode=RetrievalMode.NAIVE,
        status=AnswerStatus.ABSTAINED,
        answer="답변",
    )
    assert turn.citations == []


def test_session_info_defaults_expires_at_and_turns() -> None:
    info = build_session_info(turn_count=0, turns=[])
    assert info.expires_at is None
    assert info.turns == []


def test_session_info_accepts_turns_equal_to_turn_count() -> None:
    turns = [build_session_turn()] * TURN_COUNT
    assert len(build_session_info(TURN_COUNT, turns).turns) == TURN_COUNT


def test_session_info_accepts_fewer_turns_than_turn_count() -> None:
    info = build_session_info(TURN_COUNT, [build_session_turn()])
    assert info.turn_count == TURN_COUNT


def test_session_info_rejects_more_turns_than_turn_count() -> None:
    turns = [build_session_turn()] * TURN_COUNT
    with pytest.raises(ValidationError, match="turn_count"):
        build_session_info(turn_count=1, turns=turns)


def test_session_info_rejects_negative_turn_count() -> None:
    with pytest.raises(ValidationError):
        build_session_info(turn_count=-1, turns=[])
