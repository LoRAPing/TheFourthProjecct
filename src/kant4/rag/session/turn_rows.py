from collections.abc import Callable, Sequence

from kant4.rag.session.connection_protocols import SqlRow
from kant4.rag.session.errors import SessionTurnPayloadError, wrap_session_errors
from kant4.shared_model.types import SessionInfo, SessionTurn

PARSE_TURN_ACTION = "parse_session_turn"
TURN_COLUMN_INDEX = 3


def mask_turn_question(
    turn: SessionTurn, mask_text: Callable[[str], str]
) -> SessionTurn:
    return turn.model_copy(update={"question": mask_text(turn.question)})


def read_turn_from_payload(raw_turn: object, session_id: str) -> SessionTurn:
    with wrap_session_errors(SessionTurnPayloadError, PARSE_TURN_ACTION, session_id):
        return SessionTurn.model_validate(raw_turn)


def read_session_info(session_id: str, rows: Sequence[SqlRow]) -> SessionInfo | None:
    if not rows:
        return None
    created_at, last_active_at, turn_count, _ = rows[0]
    turns = [
        read_turn_from_payload(row[TURN_COLUMN_INDEX], session_id)
        for row in rows
        if row[TURN_COLUMN_INDEX] is not None
    ]
    return SessionInfo.model_validate(
        {
            "session_id": session_id,
            "created_at": created_at,
            "last_active_at": last_active_at,
            "expires_at": None,
            "turn_count": turn_count,
            "turns": turns,
        }
    )
