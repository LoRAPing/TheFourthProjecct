from redis import Redis

from kant4.rag.cache.cache_key import abbreviate_cache_key
from kant4.rag.cache.errors import (
    AnswerCacheCloseError,
    AnswerCacheEntryInvalidError,
    AnswerCacheReadError,
    AnswerCacheWriteError,
    wrap_answer_cache_errors,
)
from kant4.shared_model.types import AnswerStatus, QAResult
from kant4.util import GuardedCaller

FIND_ANSWER_ACTION = "find_cached_answer"
STORE_ANSWER_ACTION = "store_cached_answer"
PARSE_ENTRY_ACTION = "parse_cached_answer"
CLOSE_ACTION = "close_answer_cache_client"


def parse_cached_answer(raw_entry: str | bytes, key: str) -> QAResult:
    with wrap_answer_cache_errors(
        AnswerCacheEntryInvalidError, PARSE_ENTRY_ACTION, abbreviate_cache_key(key)
    ):
        return QAResult.model_validate_json(raw_entry)


class RedisAnswerCache:
    def __init__(
        self, client: Redis, ttl_seconds: int, guarded_caller: GuardedCaller
    ) -> None:
        self._client = client
        self._ttl_seconds = ttl_seconds
        self._guarded_caller = guarded_caller

    def close(self) -> None:
        try:
            with wrap_answer_cache_errors(AnswerCacheCloseError, CLOSE_ACTION, None):
                self._client.close()
        finally:
            self._guarded_caller.close()

    def find_answer(self, key: str) -> QAResult | None:
        raw_entry = self._read_entry(key)
        if raw_entry is None:
            return None
        try:
            result = parse_cached_answer(raw_entry, key)
        except AnswerCacheEntryInvalidError:
            return None
        if result.response.status is AnswerStatus.ERROR:
            return None
        return result

    def store_answer(self, key: str, result: QAResult) -> bool:
        if result.response.status is AnswerStatus.ERROR:
            return False
        with wrap_answer_cache_errors(
            AnswerCacheWriteError, STORE_ANSWER_ACTION, abbreviate_cache_key(key)
        ):
            self._guarded_caller.call(
                lambda: self._client.set(
                    key, result.model_dump_json(), ex=self._ttl_seconds
                )
            )
        return True

    def _read_entry(self, key: str) -> str | bytes | None:
        with wrap_answer_cache_errors(
            AnswerCacheReadError, FIND_ANSWER_ACTION, abbreviate_cache_key(key)
        ):
            return self._guarded_caller.call(lambda: self._client.get(key))
