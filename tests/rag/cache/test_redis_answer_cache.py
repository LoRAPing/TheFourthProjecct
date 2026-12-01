import json
import logging

import pytest

from kant4.rag.cache import AnswerCache, NoAnswerCache
from kant4.shared_model.types import AnswerStatus
from tests.rag.cache.builders import (
    ANSWER_TEXT,
    TTL_SECONDS,
    build_answered_result,
    build_error_result,
    build_redis_answer_cache,
)

KEY = "kant4:answer:0123456789abcdef"
SECOND_KEY = "kant4:answer:fedcba9876543210"
BROKEN_ENTRY = "{not json"


def test_implementations_conform_to_the_answer_cache_protocol() -> None:
    cache, _, _ = build_redis_answer_cache()
    assert isinstance(cache, AnswerCache)
    assert isinstance(NoAnswerCache(), AnswerCache)


def test_stored_answer_is_read_back_unchanged() -> None:
    cache, _, _ = build_redis_answer_cache()
    result = build_answered_result()
    assert cache.store_answer(KEY, result) is True
    assert cache.find_answer(KEY) == result


def test_unknown_key_is_a_miss() -> None:
    cache, _, _ = build_redis_answer_cache()
    assert cache.find_answer(KEY) is None


def test_every_stored_key_has_a_ttl() -> None:
    cache, client, _ = build_redis_answer_cache()
    cache.store_answer(KEY, build_answered_result())
    cache.store_answer(SECOND_KEY, build_answered_result("다른 답변"))
    for key in (KEY, SECOND_KEY):
        assert 0 < client.ttl(key) <= TTL_SECONDS


def test_error_result_is_not_stored() -> None:
    cache, client, _ = build_redis_answer_cache()
    assert cache.store_answer(KEY, build_error_result()) is False
    assert client.exists(KEY) == 0


def test_error_entry_found_in_redis_is_not_returned() -> None:
    cache, client, _ = build_redis_answer_cache()
    client.set(KEY, build_error_result().model_dump_json())
    assert cache.find_answer(KEY) is None


def test_broken_json_is_a_miss_with_a_named_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    cache, client, _ = build_redis_answer_cache()
    client.set(KEY, BROKEN_ENTRY)
    assert cache.find_answer(KEY) is None
    [record] = caplog.records
    assert "action=parse_cached_answer" in record.getMessage()
    assert "error=AnswerCacheEntryInvalidError" in record.getMessage()
    assert BROKEN_ENTRY not in caplog.text


def test_entry_in_an_old_format_is_a_miss() -> None:
    cache, client, _ = build_redis_answer_cache()
    old_entry = json.loads(build_answered_result().model_dump_json())
    del old_entry["response"]["meta"]
    client.set(KEY, json.dumps(old_entry))
    assert cache.find_answer(KEY) is None


def test_entry_of_a_changed_contract_is_a_miss() -> None:
    cache, client, _ = build_redis_answer_cache()
    changed_entry = json.loads(build_answered_result().model_dump_json())
    changed_entry["response"]["status"] = "no_such_status"
    client.set(KEY, json.dumps(changed_entry))
    assert cache.find_answer(KEY) is None


def test_overwriting_a_broken_entry_makes_it_readable_again() -> None:
    cache, client, _ = build_redis_answer_cache()
    client.set(KEY, BROKEN_ENTRY)
    cache.store_answer(KEY, build_answered_result())
    found_result = cache.find_answer(KEY)
    assert found_result is not None
    assert found_result.response.answer == ANSWER_TEXT
    assert found_result.response.status is AnswerStatus.ANSWERED
