from typing import Final

SCHEMA_LOCK_ID: Final = 7_431_020_004

ACQUIRE_SCHEMA_LOCK: Final = "SELECT pg_advisory_xact_lock(%s)"

CREATE_SESSIONS_TABLE: Final = """
CREATE TABLE IF NOT EXISTS kant4_sessions (
    session_id      text PRIMARY KEY,
    created_at      timestamptz NOT NULL,
    last_active_at  timestamptz NOT NULL,
    turn_count      integer NOT NULL
)
"""

CREATE_TURNS_TABLE: Final = """
CREATE TABLE IF NOT EXISTS kant4_session_turns (
    session_id  text NOT NULL REFERENCES kant4_sessions (session_id) ON DELETE CASCADE,
    seq         integer NOT NULL,
    request_id  text NOT NULL,
    asked_at    timestamptz NOT NULL,
    turn        jsonb NOT NULL,
    PRIMARY KEY (session_id, seq)
)
"""

UPSERT_SESSION_AND_COUNT_TURN: Final = """
INSERT INTO kant4_sessions AS s (session_id, created_at, last_active_at, turn_count)
VALUES (%s, %s, %s, 1)
ON CONFLICT (session_id) DO UPDATE
    SET last_active_at = GREATEST(s.last_active_at, EXCLUDED.last_active_at),
        turn_count     = s.turn_count + 1
RETURNING turn_count
"""

INSERT_TURN: Final = """
INSERT INTO kant4_session_turns (session_id, seq, request_id, asked_at, turn)
VALUES (%s, %s, %s, %s, %s::jsonb)
"""

SELECT_SESSION_WITH_LATEST_TURNS: Final = """
SELECT s.created_at, s.last_active_at, s.turn_count, t.turn
FROM kant4_sessions s
LEFT JOIN LATERAL (
    SELECT seq, turn FROM kant4_session_turns
    WHERE session_id = s.session_id
    ORDER BY seq DESC
    LIMIT %s
) t ON true
WHERE s.session_id = %s
ORDER BY t.seq ASC NULLS LAST
"""
