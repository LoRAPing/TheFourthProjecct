from collections.abc import Iterator

import pytest
from pydantic import SecretStr

from kant4.rag.cache import (
    AnswerCacheConnectionError,
    NoAnswerCache,
    RedisAnswerCache,
    clear_answer_cache_instances,
    create_answer_cache,
)
from kant4.shared_model.errors import InvalidInputError
from kant4.util import CacheSettings
from tests.rag.cache.builders import LEAKED_CREDENTIAL, LEAKED_REDIS_URL

OTHER_REDIS_URL = "redis://redis:6379/1"
BROKEN_REDIS_URL = f"redis://default:{LEAKED_CREDENTIAL}@redis:not-a-port/0"


@pytest.fixture(autouse=True)
def isolate_answer_cache_instances() -> Iterator[None]:
    clear_answer_cache_instances()
    yield
    clear_answer_cache_instances()


def build_enabled_settings(redis_url: str = LEAKED_REDIS_URL) -> CacheSettings:
    return CacheSettings(redis_url=SecretStr(redis_url), answer_cache_enabled=True)


def test_default_settings_give_the_no_op_cache() -> None:
    assert isinstance(create_answer_cache(CacheSettings()), NoAnswerCache)


def test_a_redis_address_alone_does_not_turn_the_answer_cache_on() -> None:
    settings = CacheSettings(redis_url=SecretStr(LEAKED_REDIS_URL))
    assert isinstance(create_answer_cache(settings), NoAnswerCache)


def test_enabled_settings_give_a_redis_cache_without_connecting() -> None:
    assert isinstance(create_answer_cache(build_enabled_settings()), RedisAnswerCache)


def test_same_settings_give_the_same_instance() -> None:
    first_cache = create_answer_cache(build_enabled_settings())
    assert create_answer_cache(build_enabled_settings()) is first_cache


def test_different_settings_give_different_instances() -> None:
    first_cache = create_answer_cache(build_enabled_settings())
    other_cache = create_answer_cache(build_enabled_settings(OTHER_REDIS_URL))
    assert other_cache is not first_cache


def test_clearing_the_instances_builds_a_new_cache() -> None:
    first_cache = create_answer_cache(build_enabled_settings())
    clear_answer_cache_instances()
    assert create_answer_cache(build_enabled_settings()) is not first_cache


def test_enabled_cache_without_an_address_is_an_invalid_input() -> None:
    with pytest.raises(InvalidInputError) as raised:
        create_answer_cache(CacheSettings(answer_cache_enabled=True))
    assert "REDIS_URL" in str(raised.value)


def test_unusable_address_becomes_the_connection_error_without_the_address() -> None:
    with pytest.raises(AnswerCacheConnectionError) as raised:
        create_answer_cache(build_enabled_settings(BROKEN_REDIS_URL))
    assert raised.value.__cause__ is not None
    assert LEAKED_CREDENTIAL not in str(raised.value)
