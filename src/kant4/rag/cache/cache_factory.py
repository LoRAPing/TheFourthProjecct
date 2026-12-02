from kant4.rag.cache.no_answer_cache import NoAnswerCache
from kant4.rag.cache.redis_answer_cache import RedisAnswerCache
from kant4.rag.cache.redis_client import OUTAGE_ERRORS, create_redis_client
from kant4.rag.cache.store import AnswerCache
from kant4.shared_model.errors import InvalidInputError
from kant4.util import (
    DEFAULT_COOLDOWN_SECONDS,
    CacheSettings,
    GuardedCaller,
    InstanceCache,
    close_every_resource,
)

ANSWER_CACHE_INSTANCES: InstanceCache[CacheSettings, AnswerCache] = InstanceCache()


def build_answer_cache(settings: CacheSettings) -> AnswerCache:
    if not settings.answer_cache_enabled:
        return NoAnswerCache()
    if settings.redis_url is None:
        raise InvalidInputError(
            "CACHE_ENABLED=true 인데 REDIS_URL 이 없다. 환경변수 REDIS_URL 을 채운다"
        )
    client = create_redis_client(
        settings.redis_url.get_secret_value(), settings.redis_timeout_seconds
    )
    guarded_caller = GuardedCaller(
        settings.redis_timeout_seconds, DEFAULT_COOLDOWN_SECONDS, OUTAGE_ERRORS
    )
    return RedisAnswerCache(client, settings.answer_cache_ttl_seconds, guarded_caller)


def create_answer_cache(settings: CacheSettings) -> AnswerCache:
    return ANSWER_CACHE_INSTANCES.find_or_build_instance(
        settings, lambda: build_answer_cache(settings)
    )


def close_answer_caches() -> None:
    close_every_resource(ANSWER_CACHE_INSTANCES.take_instances())


def clear_answer_cache_instances() -> None:
    ANSWER_CACHE_INSTANCES.clear_instances()
