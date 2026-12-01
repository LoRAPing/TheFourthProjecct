from collections.abc import Sequence
from contextlib import AbstractContextManager
from datetime import datetime
from typing import LiteralString, Protocol

SqlParameter = str | int | datetime
SqlRow = tuple[object, ...]


class SessionCursor(Protocol):
    def fetchone(self) -> SqlRow | None: ...

    def fetchall(self) -> list[SqlRow]: ...


class SessionConnection(Protocol):
    def execute(
        self, query: LiteralString, params: Sequence[SqlParameter] | None = None
    ) -> SessionCursor: ...


class SessionConnectionPool(Protocol):
    def open_connection(self) -> AbstractContextManager[SessionConnection]: ...
