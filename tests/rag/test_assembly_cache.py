from collections.abc import Iterator
from pathlib import Path

import pytest
from fakeredis import FakeRedis, FakeServer
from pydantic import SecretStr

from kant4.rag.assembly import create_answer_service, create_retriever
from kant4.rag.cache import clear_answer_cache_instances
from kant4.shared_model.interfaces import AnswerService
from kant4.shared_model.types import IndexManifest, ModelRole
from kant4.util import CacheSettings, RetrievalModeSetting, RetrievalSettings, Settings
from tests.rag.builders import (
    DEFAULT_TEST_RETRIEVAL_COUNT,
    build_manifest_for_settings,
    build_query_request,
    build_request_context,
    build_test_settings,
)
from tests.rag.cache.builders import inspect_keys

CACHE_REDIS_URL = "redis://redis:6379/0"
ANSWER_TTL_SECONDS = 300
TWO_KEYS = 2


@pytest.fixture
def fake_answer_redis(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeRedis]:
    client = FakeRedis(server=FakeServer(), decode_responses=True)

    def create_fake_client(redis_url: str, timeout_seconds: float) -> FakeRedis:
        return client

    monkeypatch.setattr(
        "kant4.rag.cache.cache_factory.create_redis_client", create_fake_client
    )
    clear_answer_cache_instances()
    yield client
    clear_answer_cache_instances()


def build_cached_settings(tmp_path: Path) -> Settings:
    return build_test_settings(tmp_path).model_copy(
        update={
            "cache": CacheSettings(
                redis_url=SecretStr(CACHE_REDIS_URL),
                answer_cache_enabled=True,
                answer_cache_ttl_seconds=ANSWER_TTL_SECONDS,
            )
        }
    )


def build_service(
    settings: Settings,
    manifest: IndexManifest,
    role: ModelRole = ModelRole.BASE,
) -> AnswerService:
    return create_answer_service(settings, create_retriever(settings, manifest), role)


async def ask_hit_flag(service: AnswerService) -> bool:
    result = await service.answer_question(
        build_query_request(), build_request_context()
    )
    return result.response.meta.cache_hit


async def test_second_identical_question_hits_the_answer_cache(
    tmp_path: Path, fake_answer_redis: FakeRedis
) -> None:
    settings = build_cached_settings(tmp_path)
    service = build_service(settings, build_manifest_for_settings(settings))
    assert await ask_hit_flag(service) is False
    assert await ask_hit_flag(service) is True
    assert inspect_keys(fake_answer_redis).dbsize() == 1
    stored_key = str(inspect_keys(fake_answer_redis).randomkey())
    assert stored_key.startswith("kant4:answer:")
    assert 0 < fake_answer_redis.ttl(stored_key) <= ANSWER_TTL_SECONDS


async def test_default_settings_never_hit_and_never_touch_redis(
    tmp_path: Path, fake_answer_redis: FakeRedis
) -> None:
    settings = build_test_settings(tmp_path)
    service = build_service(settings, build_manifest_for_settings(settings))
    assert await ask_hit_flag(service) is False
    assert await ask_hit_flag(service) is False
    assert inspect_keys(fake_answer_redis).dbsize() == 0


async def test_a_new_index_fingerprint_does_not_hit_the_old_answer(
    tmp_path: Path, fake_answer_redis: FakeRedis
) -> None:
    settings = build_cached_settings(tmp_path)
    manifest = build_manifest_for_settings(settings)
    assert await ask_hit_flag(build_service(settings, manifest)) is False
    assert await ask_hit_flag(build_service(settings, manifest)) is True
    reindexed_manifest = manifest.model_copy(update={"fingerprint": "reindexed"})
    assert await ask_hit_flag(build_service(settings, reindexed_manifest)) is False
    assert inspect_keys(fake_answer_redis).dbsize() == TWO_KEYS


async def test_another_default_mode_does_not_hit(
    tmp_path: Path, fake_answer_redis: FakeRedis
) -> None:
    settings = build_cached_settings(tmp_path)
    manifest = build_manifest_for_settings(settings)
    await ask_hit_flag(build_service(settings, manifest))
    naive_settings = settings.model_copy(
        update={
            "retrieval": RetrievalSettings(
                default_mode=RetrievalModeSetting.NAIVE,
                default_count=DEFAULT_TEST_RETRIEVAL_COUNT,
            )
        }
    )
    assert settings.retrieval.default_mode is not RetrievalModeSetting.NAIVE
    assert await ask_hit_flag(build_service(naive_settings, manifest)) is False


async def test_another_model_role_does_not_hit(
    tmp_path: Path, fake_answer_redis: FakeRedis
) -> None:
    settings = build_cached_settings(tmp_path)
    manifest = build_manifest_for_settings(settings)
    await ask_hit_flag(build_service(settings, manifest, ModelRole.BASE))
    assert (
        await ask_hit_flag(build_service(settings, manifest, ModelRole.TUNED)) is False
    )
