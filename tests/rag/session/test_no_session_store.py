from kant4.rag.session import NoSessionStore, SessionRecorder
from kant4.shared_model.interfaces import SessionService
from tests.rag.session.builders import SESSION_ID, build_turn

DEFAULT_PAGE_LIMIT = 20


def test_no_session_store_satisfies_both_session_protocols() -> None:
    store = NoSessionStore()
    assert isinstance(store, SessionRecorder)
    assert isinstance(store, SessionService)


async def test_get_session_finds_no_session_even_after_an_append() -> None:
    store = NoSessionStore()
    store.append_turn(SESSION_ID, build_turn(1))
    assert await store.get_session(SESSION_ID, DEFAULT_PAGE_LIMIT) is None
