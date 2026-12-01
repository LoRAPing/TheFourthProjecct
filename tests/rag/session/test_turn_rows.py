import logging

import pytest
from pydantic import ValidationError

from kant4.rag.session import SessionTurnPayloadError
from kant4.rag.session.turn_rows import (
    PARSE_TURN_ACTION,
    mask_turn_question,
    read_session_info,
    read_turn_from_payload,
)
from kant4.shared_model.types import SessionTurn
from tests.rag.session.builders import (
    FIRST_ASKED_AT,
    SESSION_ID,
    TURN_ANSWER,
    TURN_QUESTION,
    build_turn,
)

TURN_COUNT = 4


def build_turn_payload(number: int = 1) -> object:
    return build_turn(number).model_dump(mode="json")


def test_mask_turn_question_replaces_only_the_question() -> None:
    turn = build_turn(1, question="a@b.com")
    masked_turn = mask_turn_question(turn, lambda text: text.replace("a@b.com", "[X]"))
    assert masked_turn.question == "[X]"
    assert masked_turn.answer == turn.answer
    assert masked_turn.citations == turn.citations
    assert turn.question == "a@b.com"


def test_read_turn_from_payload_builds_the_turn_from_stored_json() -> None:
    assert read_turn_from_payload(build_turn_payload(), SESSION_ID) == build_turn(1)


@pytest.mark.parametrize(
    "broken_payload",
    [None, "not an object", {"question": TURN_QUESTION}, ["list"], 3],
)
def test_read_turn_from_payload_raises_the_named_error_for_a_broken_payload(
    broken_payload: object,
) -> None:
    with pytest.raises(SessionTurnPayloadError) as raised:
        read_turn_from_payload(broken_payload, SESSION_ID)
    assert isinstance(raised.value.__cause__, ValidationError)


def test_read_turn_from_payload_logs_without_the_question_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    broken_payload = {"question": TURN_QUESTION, "answer": TURN_ANSWER}
    with pytest.raises(SessionTurnPayloadError):
        read_turn_from_payload(broken_payload, SESSION_ID)
    assert f"action={PARSE_TURN_ACTION}" in caplog.text
    assert "error=SessionTurnPayloadError" in caplog.text
    assert TURN_QUESTION not in caplog.text
    assert TURN_ANSWER not in caplog.text


def test_read_session_info_returns_none_without_rows() -> None:
    assert read_session_info(SESSION_ID, []) is None


def test_read_session_info_returns_an_empty_turn_list_for_a_header_only_row() -> None:
    session_info = read_session_info(
        SESSION_ID, [(FIRST_ASKED_AT, FIRST_ASKED_AT, TURN_COUNT, None)]
    )
    assert session_info is not None
    assert session_info.turns == []
    assert session_info.turn_count == TURN_COUNT
    assert session_info.expires_at is None


def test_read_session_info_keeps_the_row_order_of_the_turns() -> None:
    rows = [
        (FIRST_ASKED_AT, FIRST_ASKED_AT, 2, build_turn_payload(1)),
        (FIRST_ASKED_AT, FIRST_ASKED_AT, 2, build_turn_payload(2)),
    ]
    session_info = read_session_info(SESSION_ID, rows)
    assert session_info is not None
    assert session_info.turns == [build_turn(1), build_turn(2)]
    assert all(isinstance(turn, SessionTurn) for turn in session_info.turns)


def test_read_session_info_fails_on_one_broken_turn_instead_of_hiding_it() -> None:
    rows = [
        (FIRST_ASKED_AT, FIRST_ASKED_AT, 2, build_turn_payload(1)),
        (FIRST_ASKED_AT, FIRST_ASKED_AT, 2, {"question": "깨진 턴"}),
    ]
    with pytest.raises(SessionTurnPayloadError):
        read_session_info(SESSION_ID, rows)
