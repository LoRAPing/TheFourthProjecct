import asyncio
import re
from collections.abc import Callable

from kant4.rag.session.connection_protocols import (
    SessionConnection,
    SessionConnectionPool,
)
from kant4.rag.session.errors import (
    SessionHistoryReadError,
    SessionIdInvalidError,
    SessionSchemaCreationError,
    SessionTurnAppendError,
    build_logged_error,
    wrap_session_errors,
)
from kant4.rag.session.sql_statements import (
    ACQUIRE_SCHEMA_LOCK,
    CREATE_SESSIONS_TABLE,
    CREATE_TURNS_TABLE,
    INSERT_TURN,
    SCHEMA_LOCK_ID,
    SELECT_SESSION_WITH_LATEST_TURNS,
    UPSERT_SESSION_AND_COUNT_TURN,
)
from kant4.rag.session.turn_rows import (
    mask_turn_question,
    read_session_info,
)
from kant4.shared_model.types import SESSION_ID_PATTERN, SessionInfo, SessionTurn

CREATE_SCHEMA_ACTION = "create_session_schema"
APPEND_TURN_ACTION = "append_session_turn"
READ_HISTORY_ACTION = "read_session_history"
SESSION_ID_FORMAT = re.compile(SESSION_ID_PATTERN)
SEQUENCE_COLUMN_INDEX = 0


def check_session_id(session_id: str, action: str) -> None:
    if SESSION_ID_FORMAT.fullmatch(session_id) is None:
        raise build_logged_error(
            SessionIdInvalidError,
            action,
            None,
            "세션 ID 는 영문 · 숫자 · - _ 로 8자 이상 128자 이하여야 한다",
        )


def read_sequence_number(
    connection: SessionConnection, session_id: str, turn: SessionTurn
) -> int:
    row = connection.execute(
        UPSERT_SESSION_AND_COUNT_TURN, (session_id, turn.asked_at, turn.asked_at)
    ).fetchone()
    sequence_number = None if row is None else row[SEQUENCE_COLUMN_INDEX]
    if not isinstance(sequence_number, int):
        raise build_logged_error(
            SessionTurnAppendError,
            APPEND_TURN_ACTION,
            session_id,
            "세션 행을 갱신했지만 턴 순번을 돌려받지 못했다",
        )
    return sequence_number


class PostgresSessionStore:
    def __init__(
        self, pool: SessionConnectionPool, mask_text: Callable[[str], str]
    ) -> None:
        self._pool = pool
        self._mask_text = mask_text
        self._schema_ready = False

    def append_turn(self, session_id: str, turn: SessionTurn) -> None:
        check_session_id(session_id, APPEND_TURN_ACTION)
        self._ensure_schema()
        with wrap_session_errors(
            SessionTurnAppendError, APPEND_TURN_ACTION, session_id
        ):
            masked_turn = mask_turn_question(turn, self._mask_text)
            with self._pool.open_connection() as connection:
                sequence_number = read_sequence_number(
                    connection, session_id, masked_turn
                )
                connection.execute(
                    INSERT_TURN,
                    (
                        session_id,
                        sequence_number,
                        masked_turn.request_id,
                        masked_turn.asked_at,
                        masked_turn.model_dump_json(),
                    ),
                )

    async def get_session(self, session_id: str, limit: int) -> SessionInfo | None:
        return await asyncio.to_thread(self._read_session, session_id, limit)

    def _read_session(self, session_id: str, limit: int) -> SessionInfo | None:
        check_session_id(session_id, READ_HISTORY_ACTION)
        self._ensure_schema()
        with wrap_session_errors(
            SessionHistoryReadError, READ_HISTORY_ACTION, session_id
        ):
            with self._pool.open_connection() as connection:
                rows = connection.execute(
                    SELECT_SESSION_WITH_LATEST_TURNS, (max(limit, 0), session_id)
                ).fetchall()
            return read_session_info(session_id, rows)

    def _ensure_schema(self) -> None:
        if self._schema_ready:
            return
        with (
            wrap_session_errors(SessionSchemaCreationError, CREATE_SCHEMA_ACTION, None),
            self._pool.open_connection() as connection,
        ):
            connection.execute(ACQUIRE_SCHEMA_LOCK, (SCHEMA_LOCK_ID,))
            connection.execute(CREATE_SESSIONS_TABLE)
            connection.execute(CREATE_TURNS_TABLE)
        self._schema_ready = True
