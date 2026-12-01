import time
from collections.abc import Callable
from dataclasses import dataclass

from fakeredis import FakeRedis, FakeServer

from kant4.rag.session import (
    CachedSessionStore,
    PostgresSessionStore,
    RedisSessionCache,
)
from kant4.rag.session.session_cache import build_session_cache_key
from tests.rag.cache.builders import build_guarded_caller
from tests.rag.session.builders import SESSION_ID, build_store
from tests.rag.session.fakes import FakeSessionDatabase

SESSION_CACHE_TTL_SECONDS = 900
DEFAULT_LIMIT = 20
LEAKED_REDIS_CREDENTIAL = "hunter2-redis-password"
LEAKED_REDIS_URL = f"redis://default:{LEAKED_REDIS_CREDENTIAL}@redis:6379/0"
SESSION_KEY = build_session_cache_key(SESSION_ID)


@dataclass(frozen=True)
class CachedStoreHarness:
    cached_store: CachedSessionStore
    postgres_store: PostgresSessionStore
    database: FakeSessionDatabase
    redis_cache: RedisSessionCache
    client: FakeRedis
    server: FakeServer


def build_cached_store_harness(
    read_clock: Callable[[], float] = time.monotonic,
) -> CachedStoreHarness:
    postgres_store, database = build_store()
    server = FakeServer()
    client = FakeRedis(server=server, decode_responses=True)
    redis_cache = RedisSessionCache(
        client, SESSION_CACHE_TTL_SECONDS, build_guarded_caller(read_clock)
    )
    return CachedStoreHarness(
        CachedSessionStore(postgres_store, redis_cache),
        postgres_store,
        database,
        redis_cache,
        client,
        server,
    )
