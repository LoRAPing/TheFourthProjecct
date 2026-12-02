import logging

import pytest

from kant4.rag.session import SessionCacheConnectionError
from kant4.util import GuardOpenError
from tests.rag.cache.builders import GUARD_COOLDOWN_SECONDS, AdjustableClock
from tests.rag.session.builders import SESSION_ID
from tests.rag.session.cache_builders import build_cached_store_harness
from tests.rag.session.test_redis_session_cache import build_session_info


def test_calls_during_an_outage_are_skipped_after_the_first_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = AdjustableClock()
    harness = build_cached_store_harness(clock.read_time)
    harness.server.connected = False
    with pytest.raises(SessionCacheConnectionError):
        harness.redis_cache.find_session(SESSION_ID)
    caplog.set_level(logging.WARNING)
    caplog.clear()
    with pytest.raises(SessionCacheConnectionError) as raised:
        harness.redis_cache.invalidate_session(SESSION_ID)
    assert isinstance(raised.value.__cause__, GuardOpenError)
    assert caplog.records == []


def test_cache_is_used_again_once_the_cooldown_is_over() -> None:
    clock = AdjustableClock()
    harness = build_cached_store_harness(clock.read_time)
    harness.server.connected = False
    with pytest.raises(SessionCacheConnectionError):
        harness.redis_cache.find_session(SESSION_ID)
    harness.server.connected = True
    clock.advance(GUARD_COOLDOWN_SECONDS)
    harness.redis_cache.fill_session(SESSION_ID, build_session_info())
    assert harness.redis_cache.find_session(SESSION_ID) == build_session_info()
