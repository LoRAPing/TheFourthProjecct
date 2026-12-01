from datetime import UTC, datetime, timedelta

from kant4.rag.session import PostgresSessionStore
from kant4.shared_model.types import (
    AnswerStatus,
    Citation,
    RetrievalMode,
    SessionTurn,
)
from tests.rag.session.fakes import FakeSessionDatabase

SESSION_ID = "session-0001"
OTHER_SESSION_ID = "session-0002"
TURN_REQUEST_ID = "request-1"
TURN_QUESTION = "가나전자 주식 소각 예정일은 언제인가요?"
TURN_ANSWER = "소각 예정일은 2025-07-31 입니다."
FIRST_ASKED_AT = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
LEAKED_CREDENTIAL = "hunter2-database-password"
LEAKED_DATABASE_URL = f"postgresql://kant4:{LEAKED_CREDENTIAL}@postgres:5432/kant4"
FAILURE_MESSAGE = f"cannot reach {LEAKED_DATABASE_URL}"


def mask_nothing(text: str) -> str:
    return text


def build_turn(
    number: int = 1,
    question: str = TURN_QUESTION,
    status: AnswerStatus = AnswerStatus.ANSWERED,
) -> SessionTurn:
    return SessionTurn(
        request_id=f"request-{number}",
        asked_at=FIRST_ASKED_AT + timedelta(minutes=number),
        question=question,
        retrieval_mode=RetrievalMode.HYBRID,
        status=status,
        answer=TURN_ANSWER,
        citations=[
            Citation(source_id="S1", book_id="doc-1", file_name="doc-1.md", page=2)
        ],
    )


def build_store(
    database: FakeSessionDatabase | None = None,
) -> tuple[PostgresSessionStore, FakeSessionDatabase]:
    fake_database = FakeSessionDatabase() if database is None else database
    return PostgresSessionStore(fake_database, mask_nothing), fake_database
