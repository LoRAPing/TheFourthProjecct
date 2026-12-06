import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

from kant4.rag.answering.follow_up import read_pending_question_of
from kant4.rag.answering.trace_closing import close_request_trace_without_raising
from kant4.rag.cache import AnswerCache, AnswerCacheScope, build_answer_cache_key
from kant4.shared_model.errors import ContractError
from kant4.shared_model.interfaces import AnswerService, TraceRecorder
from kant4.shared_model.types import (
    AnswerStatus,
    QAResult,
    QueryMeta,
    QueryRequest,
    RequestContext,
)

FIND_ANSWER_ACTION = "find_cached_answer"
STORE_ANSWER_ACTION = "store_cached_answer"
MILLISECONDS_PER_SECOND = 1000.0

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CacheLookup:
    result: QAResult | None
    read_failed: bool


class CachingAnswerService:
    def __init__(
        self,
        answer_service: AnswerService,
        answer_cache: AnswerCache,
        cache_scope: AnswerCacheScope,
        trace_recorder: TraceRecorder,
        read_clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._answer_service = answer_service
        self._answer_cache = answer_cache
        self._cache_scope = cache_scope
        self._trace_recorder = trace_recorder
        self._read_clock = read_clock

    async def answer_question(
        self, request: QueryRequest, ctx: RequestContext
    ) -> QAResult:
        started_at = self._read_clock()
        cache_key = build_answer_cache_key(
            self._cache_scope,
            request.question,
            request.retrieval_mode,
            read_pending_question_of(request),
        )
        try:
            lookup = await self._look_up_answer(cache_key)
        except BaseException:
            self._close_trace_after_interruption(request, ctx, started_at)
            raise
        if lookup.result is not None:
            return self._build_hit_result(lookup.result, ctx, started_at)
        result = await self._answer_service.answer_question(request, ctx)
        if not lookup.read_failed and result.response.status is not AnswerStatus.ERROR:
            await self._store_answer(cache_key, result)
        return result

    async def _look_up_answer(self, cache_key: str) -> CacheLookup:
        try:
            result = await asyncio.to_thread(self._answer_cache.find_answer, cache_key)
        except ContractError:
            return CacheLookup(result=None, read_failed=True)
        except Exception as error:
            logger.exception(
                "예상하지 못한 답변 캐시 오류 action=%s error=%s",
                FIND_ANSWER_ACTION,
                type(error).__name__,
            )
            return CacheLookup(result=None, read_failed=True)
        return CacheLookup(result=result, read_failed=False)

    async def _store_answer(self, cache_key: str, result: QAResult) -> None:
        try:
            await asyncio.to_thread(self._answer_cache.store_answer, cache_key, result)
        except ContractError:
            return
        except Exception as error:
            logger.exception(
                "예상하지 못한 답변 캐시 오류 action=%s error=%s",
                STORE_ANSWER_ACTION,
                type(error).__name__,
            )

    def _build_hit_result(
        self, cached_result: QAResult, ctx: RequestContext, started_at: float
    ) -> QAResult:
        meta = self._build_hit_meta(cached_result.response.meta, ctx, started_at)
        close_request_trace_without_raising(self._trace_recorder, ctx.trace_id, meta)
        response = cached_result.response.model_copy(
            update={"request_id": ctx.request_id, "meta": meta}
        )
        return cached_result.model_copy(update={"response": response})

    def _close_trace_after_interruption(
        self, request: QueryRequest, ctx: RequestContext, started_at: float
    ) -> None:
        model_ref = self._cache_scope.model_ref
        meta = QueryMeta(
            retrieval_mode=request.retrieval_mode
            or self._cache_scope.default_retrieval_mode,
            latency_ms=(self._read_clock() - started_at) * MILLISECONDS_PER_SECOND,
            trace_id=ctx.trace_id,
            model_name=model_ref.model_name,
            model_role=model_ref.role,
            adapter_commit_sha=model_ref.adapter_commit_sha,
            prompt_version=self._cache_scope.prompt_version,
        )
        close_request_trace_without_raising(self._trace_recorder, ctx.trace_id, meta)

    def _build_hit_meta(
        self, cached_meta: QueryMeta, ctx: RequestContext, started_at: float
    ) -> QueryMeta:
        return cached_meta.model_copy(
            update={
                "latency_ms": (self._read_clock() - started_at)
                * MILLISECONDS_PER_SECOND,
                "input_tokens": None,
                "output_tokens": None,
                "cost_usd": None,
                "cache_hit": True,
                "trace_id": ctx.trace_id,
            }
        )
