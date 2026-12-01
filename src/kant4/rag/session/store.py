from typing import Protocol, runtime_checkable

from kant4.shared_model.interfaces import SessionService
from kant4.shared_model.types import SessionTurn


@runtime_checkable
class SessionRecorder(Protocol):
    def append_turn(self, session_id: str, turn: SessionTurn) -> None: ...


class SessionStore(SessionRecorder, SessionService, Protocol):
    pass
