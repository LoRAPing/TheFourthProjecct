import time
from collections.abc import Callable
from dataclasses import replace
from typing import Protocol

from fakeredis import FakeRedis, FakeServer

from kant4.rag.cache import AnswerCacheScope, RedisAnswerCache
from kant4.rag.cache.redis_client import OUTAGE_ERRORS
from kant4.shared_model.types import (
    AnswerStatus,
    Citation,
    ErrorCode,
    GenConfig,
    ModelRef,
    ModelRole,
    QAResult,
    QueryMeta,
    QueryResponse,
    RetrievalMode,
)
from kant4.util import GuardedCaller
from tests.rag.builders import SAMPLE_QUESTION

TTL_SECONDS = 600
GUARD_DEADLINE_SECONDS = 2.0
GUARD_COOLDOWN_SECONDS = 5.0
LEAKED_CREDENTIAL = "hunter2-redis-password"
LEAKED_REDIS_URL = f"redis://default:{LEAKED_CREDENTIAL}@redis:6379/0"
ANSWER_TEXT = "소각 예정일은 2025-07-31 입니다."
CACHED_REQUEST_ID = "request-cached"
CACHED_TRACE_ID = "trace-cached"
PROMPT_VERSION = "prompt-v1"


def build_scope() -> AnswerCacheScope:
    return AnswerCacheScope(
        index_name="default",
        embedder_id="embedder-1",
        index_fingerprint="fingerprint-1",
        reranker_id="reranker-1",
        retrieval_count=5,
        default_retrieval_mode=RetrievalMode.HYBRID,
        prompt_version=PROMPT_VERSION,
        model_ref=ModelRef(role=ModelRole.BASE, model_name="base-model"),
        gen_config=GenConfig(do_sample=False, max_new_tokens=100),
        context_max_input_tokens=8192,
        context_reserved_output_tokens=1024,
    )


def build_other_scopes() -> dict[str, AnswerCacheScope]:
    scope = build_scope()
    return {
        "index_name": replace(scope, index_name="other"),
        "embedder_id": replace(scope, embedder_id="embedder-2"),
        "fingerprint": replace(scope, index_fingerprint="fingerprint-2"),
        "reranker_id": replace(scope, reranker_id="reranker-2"),
        "retrieval_count": replace(scope, retrieval_count=6),
        "default_mode": replace(scope, default_retrieval_mode=RetrievalMode.NAIVE),
        "prompt_version": replace(scope, prompt_version="prompt-v2"),
        "model_name": replace(
            scope, model_ref=scope.model_ref.model_copy(update={"model_name": "other"})
        ),
        "model_role": replace(
            scope,
            model_ref=scope.model_ref.model_copy(update={"role": ModelRole.TUNED}),
        ),
        "adapter_commit": replace(
            scope,
            model_ref=scope.model_ref.model_copy(update={"adapter_commit_sha": "abc"}),
        ),
        "temperature": replace(
            scope,
            gen_config=scope.gen_config.model_copy(
                update={"do_sample": True, "temperature": 0.7}
            ),
        ),
        "max_new_tokens": replace(
            scope,
            gen_config=scope.gen_config.model_copy(update={"max_new_tokens": 101}),
        ),
        "context_input_budget": replace(scope, context_max_input_tokens=4096),
        "context_output_budget": replace(scope, context_reserved_output_tokens=512),
    }


def build_cached_meta() -> QueryMeta:
    return QueryMeta(
        retrieval_mode=RetrievalMode.HYBRID,
        latency_ms=812.5,
        input_tokens=120,
        output_tokens=30,
        cache_hit=False,
        trace_id=CACHED_TRACE_ID,
        model_name="base-model",
        model_role=ModelRole.BASE,
        prompt_version=PROMPT_VERSION,
    )


def build_answered_result(answer: str = ANSWER_TEXT) -> QAResult:
    return QAResult(
        response=QueryResponse(
            request_id=CACHED_REQUEST_ID,
            status=AnswerStatus.ANSWERED,
            answer=answer,
            reason=SAMPLE_QUESTION,
            citations=[
                Citation(source_id="S1", book_id="doc-1", file_name="doc-1.md", page=2)
            ],
            meta=build_cached_meta(),
        ),
        final_context=[],
    )


def build_error_result() -> QAResult:
    return QAResult(
        response=QueryResponse(
            request_id=CACHED_REQUEST_ID,
            status=AnswerStatus.ERROR,
            answer="오류",
            reason="오류",
            error_code=ErrorCode.INTERNAL,
            meta=build_cached_meta(),
        )
    )


def build_fake_redis() -> tuple[FakeRedis, FakeServer]:
    server = FakeServer()
    return FakeRedis(server=server, decode_responses=True), server


class AdjustableClock:
    def __init__(self) -> None:
        self._now = 1000.0

    def read_time(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


def build_guarded_caller(
    read_clock: Callable[[], float] = time.monotonic,
    deadline_seconds: float = GUARD_DEADLINE_SECONDS,
) -> GuardedCaller:
    return GuardedCaller(
        deadline_seconds, GUARD_COOLDOWN_SECONDS, OUTAGE_ERRORS, read_clock
    )


def build_redis_answer_cache(
    read_clock: Callable[[], float] = time.monotonic,
) -> tuple[RedisAnswerCache, FakeRedis, FakeServer]:
    client, server = build_fake_redis()
    guarded_caller = build_guarded_caller(read_clock)
    return RedisAnswerCache(client, TTL_SECONDS, guarded_caller), client, server


class KeyInspector(Protocol):
    def dbsize(self) -> int: ...

    def randomkey(self) -> bytes | str | None: ...


def inspect_keys(client: FakeRedis) -> KeyInspector:
    return client
