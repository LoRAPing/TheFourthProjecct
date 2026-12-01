import logging
from collections.abc import Callable
from dataclasses import dataclass

import pytest
from fakeredis import FakeRedis, FakeServer
from redis.exceptions import RedisError
from redis.exceptions import TimeoutError as RedisTimeoutError

from kant4.rag.cache import (
    AnswerCacheConnectionError,
    AnswerCacheEntryInvalidError,
    AnswerCacheError,
    AnswerCacheReadError,
    AnswerCacheWriteError,
    RedisAnswerCache,
    wrap_answer_cache_errors,
)
from kant4.rag.cache.redis_answer_cache import parse_cached_answer
from kant4.shared_model.errors import ContractError
from tests.rag.cache.builders import (
    ANSWER_TEXT,
    LEAKED_CREDENTIAL,
    LEAKED_REDIS_URL,
    build_answered_result,
    build_redis_answer_cache,
)

KEY = "kant4:answer:0123456789abcdef"
KEY_DIGEST = "01234567"
FAILURE_MESSAGE = f"cannot reach {LEAKED_REDIS_URL}"
BROKEN_ENTRY = f"{{not json {ANSWER_TEXT}"


def raise_redis_error(*arguments: object, **options: object) -> None:
    raise RedisError(FAILURE_MESSAGE)


def raise_redis_timeout(*arguments: object, **options: object) -> None:
    raise RedisTimeoutError(FAILURE_MESSAGE)


@dataclass(frozen=True)
class ErrorPathCase:
    label: str
    prepare: Callable[[FakeRedis, FakeServer, pytest.MonkeyPatch], None]
    operation: Callable[[RedisAnswerCache], object]
    error_type: type[AnswerCacheError]
    action: str


def fail_get_with_redis_error(
    client: FakeRedis, server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client, "get", raise_redis_error)


def fail_get_with_timeout(
    client: FakeRedis, server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client, "get", raise_redis_timeout)


def fail_set_with_redis_error(
    client: FakeRedis, server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client, "set", raise_redis_error)


def disconnect_server(
    client: FakeRedis, server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.connected = False


def find_answer(cache: RedisAnswerCache) -> object:
    return cache.find_answer(KEY)


def store_answer(cache: RedisAnswerCache) -> object:
    return cache.store_answer(KEY, build_answered_result())


ERROR_PATH_CASES = [
    ErrorPathCase(
        "read_failure",
        fail_get_with_redis_error,
        find_answer,
        AnswerCacheReadError,
        "find_cached_answer",
    ),
    ErrorPathCase(
        "read_timeout",
        fail_get_with_timeout,
        find_answer,
        AnswerCacheConnectionError,
        "find_cached_answer",
    ),
    ErrorPathCase(
        "read_while_disconnected",
        disconnect_server,
        find_answer,
        AnswerCacheConnectionError,
        "find_cached_answer",
    ),
    ErrorPathCase(
        "write_failure",
        fail_set_with_redis_error,
        store_answer,
        AnswerCacheWriteError,
        "store_cached_answer",
    ),
    ErrorPathCase(
        "write_while_disconnected",
        disconnect_server,
        store_answer,
        AnswerCacheConnectionError,
        "store_cached_answer",
    ),
]


def run_failing_operation(
    case: ErrorPathCase, monkeypatch: pytest.MonkeyPatch
) -> AnswerCacheError:
    cache, client, server = build_redis_answer_cache()
    case.prepare(client, server, monkeypatch)
    with pytest.raises(case.error_type) as raised:
        case.operation(cache)
    return raised.value


@pytest.mark.parametrize("case", ERROR_PATH_CASES, ids=lambda case: case.label)
def test_failure_becomes_the_named_error_with_the_library_error_as_cause(
    case: ErrorPathCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = run_failing_operation(case, monkeypatch)
    assert type(error) is case.error_type
    assert isinstance(error, ContractError)
    assert isinstance(error.__cause__, Exception)


@pytest.mark.parametrize("case", ERROR_PATH_CASES, ids=lambda case: case.label)
def test_failure_logs_one_warning_with_action_and_error_class(
    case: ErrorPathCase,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    error = run_failing_operation(case, monkeypatch)
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
    ]
    assert len(messages) == 1
    assert f"action={case.action}" in messages[0]
    assert f"error={type(error).__name__}" in messages[0]
    assert f"key={KEY_DIGEST}" in messages[0]
    assert "cause=" in messages[0]


@pytest.mark.parametrize("case", ERROR_PATH_CASES, ids=lambda case: case.label)
def test_failure_log_and_message_hold_no_answer_url_credential_or_full_key(
    case: ErrorPathCase,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    error = run_failing_operation(case, monkeypatch)
    for leaked_text in (ANSWER_TEXT, LEAKED_REDIS_URL, LEAKED_CREDENTIAL, KEY):
        assert leaked_text not in caplog.text
        assert leaked_text not in str(error)
    assert all(record.exc_info is None for record in caplog.records)


def test_broken_entry_becomes_the_entry_invalid_error_with_a_cause() -> None:
    with pytest.raises(AnswerCacheEntryInvalidError) as raised:
        parse_cached_answer(BROKEN_ENTRY, KEY)
    assert raised.value.__cause__ is not None


def test_broken_entry_logs_one_warning_without_the_entry_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    with pytest.raises(AnswerCacheEntryInvalidError):
        parse_cached_answer(BROKEN_ENTRY, KEY)
    [record] = caplog.records
    assert "action=parse_cached_answer" in record.getMessage()
    assert "error=AnswerCacheEntryInvalidError" in record.getMessage()
    assert ANSWER_TEXT not in caplog.text


def test_wrapper_lets_a_named_error_through_without_logging_again(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    with (
        pytest.raises(AnswerCacheReadError) as raised,
        wrap_answer_cache_errors(AnswerCacheWriteError, "action", None),
    ):
        raise AnswerCacheReadError("이미 이름이 있다")
    assert raised.value.__cause__ is None
    assert caplog.records == []


def test_wrapper_names_an_unexpected_error_after_the_given_type() -> None:
    with (
        pytest.raises(AnswerCacheWriteError) as raised,
        wrap_answer_cache_errors(AnswerCacheWriteError, "action", None),
    ):
        raise ValueError(FAILURE_MESSAGE)
    assert isinstance(raised.value.__cause__, ValueError)
