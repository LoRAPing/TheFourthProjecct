import threading
from contextlib import AbstractContextManager

from kant4.rag.session import PostgresSessionStore, SessionDatabaseConnectionError
from kant4.rag.session.connection_protocols import SessionConnection
from kant4.shared_model.errors import ContractError
from tests.rag.session.builders import SESSION_ID, build_turn, mask_nothing

CONCURRENT_CALLS = 3
RENDEZVOUS_TIMEOUT_SECONDS = 5.0
JOIN_TIMEOUT_SECONDS = 15.0


class RendezvousPool:
    def __init__(self, party_count: int) -> None:
        self._barrier = threading.Barrier(
            party_count, timeout=RENDEZVOUS_TIMEOUT_SECONDS
        )

    def open_connection(self) -> AbstractContextManager[SessionConnection]:
        self._barrier.wait()
        raise SessionDatabaseConnectionError("연결 불가")


def test_first_uses_while_the_database_is_down_wait_for_it_side_by_side() -> None:
    store = PostgresSessionStore(RendezvousPool(CONCURRENT_CALLS), mask_nothing)
    failures: list[ContractError] = []

    def append_one_turn(number: int) -> None:
        try:
            store.append_turn(SESSION_ID, build_turn(number))
        except ContractError as error:
            failures.append(error)

    threads = [
        threading.Thread(target=append_one_turn, args=(number,), daemon=True)
        for number in range(CONCURRENT_CALLS)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(JOIN_TIMEOUT_SECONDS)
    assert len(failures) == CONCURRENT_CALLS
    assert all(type(failure) is SessionDatabaseConnectionError for failure in failures)
