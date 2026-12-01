from kant4.observability import TraceTextMasker
from kant4.rag.session.no_session_store import NoSessionStore
from kant4.rag.session.postgres_pool import LazyPostgresPool
from kant4.rag.session.postgres_store import PostgresSessionStore
from kant4.rag.session.store import SessionStore
from kant4.shared_model.errors import InvalidInputError
from kant4.util import InstanceCache, SessionSettings, SessionStoreKind, Settings
from kant4.util.secret_masking import collect_secret_values

type StoreCacheKey = tuple[SessionSettings, tuple[str, ...]]


def build_postgres_session_store(settings: Settings) -> PostgresSessionStore:
    database_url = settings.session.database_url
    if database_url is None:
        raise InvalidInputError(
            "SESSION_STORE=postgres 인데 DATABASE_URL 이 없다. "
            "환경변수 DATABASE_URL 을 채운다"
        )
    pool = LazyPostgresPool(
        database_url.get_secret_value(),
        settings.session.database_timeout_seconds,
        settings.session.database_pool_max,
    )
    masker = TraceTextMasker(collect_secret_values(settings))
    return PostgresSessionStore(pool, masker.mask_text)


def build_session_store(settings: Settings) -> SessionStore:
    if settings.session.store is SessionStoreKind.POSTGRES:
        return build_postgres_session_store(settings)
    return NoSessionStore()


def build_store_cache_key(settings: Settings) -> StoreCacheKey:
    return (settings.session, collect_secret_values(settings))


SESSION_STORE_CACHE: InstanceCache[StoreCacheKey, SessionStore] = InstanceCache()


def create_session_store(settings: Settings) -> SessionStore:
    return SESSION_STORE_CACHE.find_or_build_instance(
        build_store_cache_key(settings), lambda: build_session_store(settings)
    )


def clear_session_store_cache() -> None:
    SESSION_STORE_CACHE.clear_instances()
