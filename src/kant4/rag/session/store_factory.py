import logging

from kant4.observability import TraceTextMasker
from kant4.rag.session.cached_store import CachedSessionStore
from kant4.rag.session.no_session_store import NoSessionStore
from kant4.rag.session.postgres_pool import LazyPostgresPool
from kant4.rag.session.postgres_store import PostgresSessionStore
from kant4.rag.session.redis_client import OUTAGE_ERRORS, create_session_redis_client
from kant4.rag.session.session_cache import RedisSessionCache
from kant4.rag.session.store import SessionStore
from kant4.shared_model.errors import InvalidInputError
from kant4.util import (
    DEFAULT_COOLDOWN_SECONDS,
    CacheSettings,
    GuardedCaller,
    InstanceCache,
    SessionSettings,
    SessionStoreKind,
    Settings,
)
from kant4.util.secret_masking import collect_secret_values

type StoreCacheKey = tuple[SessionSettings, CacheSettings, tuple[str, ...]]

logger = logging.getLogger(__name__)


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


def build_cached_session_store(
    settings: Settings, session_store: SessionStore
) -> SessionStore:
    redis_url = settings.cache.redis_url
    if redis_url is None:
        raise InvalidInputError(
            "SESSION_CACHE_ENABLED=true 인데 REDIS_URL 이 없다. "
            "환경변수 REDIS_URL 을 채운다"
        )
    client = create_session_redis_client(
        redis_url.get_secret_value(), settings.cache.redis_timeout_seconds
    )
    guarded_caller = GuardedCaller(
        settings.cache.redis_timeout_seconds, DEFAULT_COOLDOWN_SECONDS, OUTAGE_ERRORS
    )
    return CachedSessionStore(
        session_store,
        RedisSessionCache(
            client, settings.cache.session_cache_ttl_seconds, guarded_caller
        ),
    )


def build_session_store(settings: Settings) -> SessionStore:
    if settings.session.store is not SessionStoreKind.POSTGRES:
        if settings.cache.session_cache_enabled:
            logger.warning(
                "SESSION_CACHE_ENABLED=true 이지만 SESSION_STORE 가 postgres 가 아니라 "
                "세션 캐시를 쓰지 않는다"
            )
        return NoSessionStore()
    postgres_store = build_postgres_session_store(settings)
    if settings.cache.session_cache_enabled:
        return build_cached_session_store(settings, postgres_store)
    return postgres_store


def build_store_cache_key(settings: Settings) -> StoreCacheKey:
    return (settings.session, settings.cache, collect_secret_values(settings))


SESSION_STORE_CACHE: InstanceCache[StoreCacheKey, SessionStore] = InstanceCache()


def create_session_store(settings: Settings) -> SessionStore:
    return SESSION_STORE_CACHE.find_or_build_instance(
        build_store_cache_key(settings), lambda: build_session_store(settings)
    )


def clear_session_store_cache() -> None:
    SESSION_STORE_CACHE.clear_instances()
