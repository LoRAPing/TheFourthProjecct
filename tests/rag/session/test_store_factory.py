import pytest
from pydantic import SecretStr

from kant4.rag.session import (
    NoSessionStore,
    PostgresSessionStore,
    SessionRecorder,
    clear_session_store_cache,
    create_session_store,
)
from kant4.shared_model.errors import InvalidInputError
from kant4.shared_model.interfaces import SessionService
from kant4.util import (
    EmbeddingSettings,
    ModelEndpointSettings,
    SessionSettings,
    SessionStoreKind,
    Settings,
)
from tests.rag.session.builders import (
    LEAKED_CREDENTIAL,
    LEAKED_DATABASE_URL,
    SESSION_ID,
    build_turn,
)
from tests.rag.session.fakes import FakeSessionDatabase

SESSION_TIMEOUT_SECONDS = 1.5
SESSION_POOL_MAX = 3
TWO_BUILDS = 2
ENDPOINT_CREDENTIAL = "endpoint-credential-for-tests"
OTHER_DATABASE_URL = "postgresql://kant4:other-credential@postgres:5432/other"


def build_postgres_settings(database_url: str = LEAKED_DATABASE_URL) -> Settings:
    return Settings(
        session=SessionSettings(
            store=SessionStoreKind.POSTGRES,
            database_url=SecretStr(database_url),
            database_timeout_seconds=SESSION_TIMEOUT_SECONDS,
            database_pool_max=SESSION_POOL_MAX,
        )
    )


def test_create_session_store_returns_the_no_op_store_for_default_settings() -> None:
    store = create_session_store(Settings())
    assert isinstance(store, NoSessionStore)
    assert isinstance(store, SessionRecorder)
    assert isinstance(store, SessionService)


def test_create_session_store_ignores_the_database_address_for_the_none_store() -> None:
    settings = Settings(
        session=SessionSettings(database_url=SecretStr(LEAKED_DATABASE_URL))
    )
    assert isinstance(create_session_store(settings), NoSessionStore)


def test_create_session_store_returns_a_postgres_store_without_connecting(
    fake_session_database: FakeSessionDatabase,
) -> None:
    store = create_session_store(build_postgres_settings())
    assert isinstance(store, PostgresSessionStore)
    assert isinstance(store, SessionRecorder)
    assert isinstance(store, SessionService)
    assert fake_session_database.connection_count == 0
    assert fake_session_database.statements == []


def test_create_session_store_gives_the_pool_the_configured_address_and_limits(
    fake_session_database: FakeSessionDatabase,
) -> None:
    create_session_store(build_postgres_settings())
    [pool_request] = fake_session_database.pool_requests
    assert pool_request.database_url == LEAKED_DATABASE_URL
    assert pool_request.timeout_seconds == SESSION_TIMEOUT_SECONDS
    assert pool_request.pool_max == SESSION_POOL_MAX


def test_create_session_store_requires_the_database_address_for_postgres() -> None:
    settings = Settings(session=SessionSettings(store=SessionStoreKind.POSTGRES))
    with pytest.raises(InvalidInputError, match="DATABASE_URL"):
        create_session_store(settings)


def test_create_session_store_returns_the_same_instance_for_the_same_settings(
    fake_session_database: FakeSessionDatabase,
) -> None:
    first_store = create_session_store(build_postgres_settings())
    second_store = create_session_store(build_postgres_settings())
    assert first_store is second_store
    assert len(fake_session_database.pool_requests) == 1


def test_create_session_store_returns_the_same_no_op_instance_for_same_settings() -> (
    None
):
    assert create_session_store(Settings()) is create_session_store(Settings())


def test_create_session_store_returns_another_instance_for_another_database(
    fake_session_database: FakeSessionDatabase,
) -> None:
    first_store = create_session_store(build_postgres_settings())
    second_store = create_session_store(build_postgres_settings(OTHER_DATABASE_URL))
    assert first_store is not second_store
    assert len(fake_session_database.pool_requests) == TWO_BUILDS


def test_clear_session_store_cache_makes_the_next_call_build_a_new_store(
    fake_session_database: FakeSessionDatabase,
) -> None:
    first_store = create_session_store(build_postgres_settings())
    clear_session_store_cache()
    second_store = create_session_store(build_postgres_settings())
    assert first_store is not second_store
    assert len(fake_session_database.pool_requests) == TWO_BUILDS


def test_a_failed_build_is_not_cached() -> None:
    settings = Settings(session=SessionSettings(store=SessionStoreKind.POSTGRES))
    for _ in range(TWO_BUILDS):
        with pytest.raises(InvalidInputError):
            create_session_store(settings)


def test_the_same_store_serves_writes_and_reads(
    fake_session_database: FakeSessionDatabase,
) -> None:
    writing_store = create_session_store(build_postgres_settings())
    reading_store = create_session_store(build_postgres_settings())
    writing_store.append_turn(SESSION_ID, build_turn(1))
    assert reading_store is writing_store
    assert fake_session_database.sessions[SESSION_ID].turn_count == 1


def test_created_store_masks_the_database_address_and_other_secrets_in_questions(
    fake_session_database: FakeSessionDatabase,
) -> None:
    endpoint = ModelEndpointSettings(
        model_name="embedding", api_token=SecretStr(ENDPOINT_CREDENTIAL)
    )
    settings = build_postgres_settings().model_copy(
        update={"embedding": EmbeddingSettings(endpoint=endpoint)}
    )
    question = f"{LEAKED_CREDENTIAL} 와 {ENDPOINT_CREDENTIAL} 와 a@b.com"
    create_session_store(settings).append_turn(
        SESSION_ID, build_turn(1, question=question)
    )
    stored_turn = fake_session_database.turns[(SESSION_ID, 1)].turn
    assert isinstance(stored_turn, dict)
    assert stored_turn["question"] == "*** 와 *** 와 [EMAIL]"
