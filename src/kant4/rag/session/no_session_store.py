from kant4.shared_model.types import SessionInfo, SessionTurn


class NoSessionStore:
    def append_turn(self, session_id: str, turn: SessionTurn) -> None:
        return None

    async def get_session(self, session_id: str, limit: int) -> SessionInfo | None:
        return None
