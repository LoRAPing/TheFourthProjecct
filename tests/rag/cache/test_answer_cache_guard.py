import logging
import threading

import pytest

from kant4.rag.cache import AnswerCacheConnectionError, RedisAnswerCache
from kant4.util import GuardOpenError
from tests.rag.cache.builders import (
    GUARD_COOLDOWN_SECONDS,
    LEAKED_CREDENTIAL,
    TTL_SECONDS,
    AdjustableClock,
    build_answered_result,
    build_fake_redis,
    build_guarded_caller,
    build_redis_answer_cache,
)

KEY = "kant4:answer:0123456789abcdef"
SLOW_DEADLINE_SECONDS = 0.05
WAIT_LIMIT_SECONDS = 5.0


def test_second_call_during_an_outage_is_skipped_without_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = AdjustableClock()
    cache, _, server = build_redis_answer_cache(clock.read_time)
    server.connected = False
    with pytest.raises(AnswerCacheConnectionError):
        cache.find_answer(KEY)
    caplog.set_level(logging.WARNING)
    caplog.clear()
    with pytest.raises(AnswerCacheConnectionError) as raised:
        cache.find_answer(KEY)
    with pytest.raises(AnswerCacheConnectionError):
        cache.store_answer(KEY, build_answered_result())
    assert isinstance(raised.value.__cause__, GuardOpenError)
    assert caplog.records == []


def test_skipped_call_is_logged_at_debug_with_action_and_error_class(
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = AdjustableClock()
    cache, _, server = build_redis_answer_cache(clock.read_time)
    server.connected = False
    with pytest.raises(AnswerCacheConnectionError):
        cache.find_answer(KEY)
    caplog.set_level(logging.DEBUG)
    caplog.clear()
    with pytest.raises(AnswerCacheConnectionError):
        cache.find_answer(KEY)
    [record] = caplog.records
    assert record.levelno == logging.DEBUG
    assert "action=find_cached_answer" in record.getMessage()
    assert "error=AnswerCacheConnectionError" in record.getMessage()
    assert "cause=GuardOpenError" in record.getMessage()


def test_cache_is_used_again_after_the_cooldown_even_if_redis_came_back_earlier() -> (
    None
):
    clock = AdjustableClock()
    cache, _, server = build_redis_answer_cache(clock.read_time)
    server.connected = False
    with pytest.raises(AnswerCacheConnectionError):
        cache.find_answer(KEY)
    server.connected = True
    with pytest.raises(AnswerCacheConnectionError):
        cache.find_answer(KEY)
    clock.advance(GUARD_COOLDOWN_SECONDS)
    assert cache.store_answer(KEY, build_answered_result()) is True
    assert cache.find_answer(KEY) == build_answered_result()


def test_call_slower_than_the_deadline_fails_fast_with_a_timeout_cause(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    client, _ = build_fake_redis()
    release_call = threading.Event()

    def hang_until_released(*arguments: object, **options: object) -> None:
        release_call.wait(WAIT_LIMIT_SECONDS)

    monkeypatch.setattr(client, "get", hang_until_released)
    slow_cache = RedisAnswerCache(
        client,
        TTL_SECONDS,
        build_guarded_caller(deadline_seconds=SLOW_DEADLINE_SECONDS),
    )
    caplog.set_level(logging.DEBUG)
    try:
        with pytest.raises(AnswerCacheConnectionError) as raised:
            slow_cache.find_answer(KEY)
    finally:
        release_call.set()
    assert isinstance(raised.value.__cause__, TimeoutError)
    assert "cause=TimeoutError" in caplog.text
    assert LEAKED_CREDENTIAL not in caplog.text
