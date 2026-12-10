import logging
import threading
import time
from collections.abc import Callable

import pytest
from fakeredis import FakeRedis, FakeServer

from kant4.model_client.transports import FakeChatTransport
from kant4.rag.answering import CachingAnswerService, SessionRecordingAnswerService
from kant4.rag.cache import (
    AnswerCache,
    AnswerCacheReadError,
    AnswerCacheWriteError,
    RedisAnswerCache,
    build_answer_cache_key,
)
from kant4.shared_model.errors import RetrievalError
from kant4.shared_model.interfaces import AnswerService
from kant4.shared_model.types import (
    AnswerStatus,
    QAResult,
    QueryRequest,
    RequestContext,
    RetrievalMode,
    SessionTurn,
)
from tests.rag.answering.test_session_recording import (
    RecordingSessionRecorder,
    SteppingClock,
)
from tests.rag.builders import (
    DEFAULT_TEST_MODE,
    SAMPLE_QUESTION,
    ServiceHarness,
    build_json_reply,
    build_request_context,
    build_service_harness,
)
from tests.rag.cache.builders import (
    GUARD_COOLDOWN_SECONDS,
    LEAKED_CREDENTIAL,
    TTL_SECONDS,
    AdjustableClock,
    build_fake_redis,
    build_guarded_caller,
    build_scope,
)
from tests.rag.conformance import assert_answer_service_conforms

SESSION_ID = "session-0001"
INTERNAL_DETAIL = "internal-detail-9876"
HIT_LATENCY_SECONDS = 0.25
TWO_RECORDS = 2


class SteppingReadClock:
    def __init__(self, readings: list[float]) -> None:
        self._readings = readings
        self._next_index = 0

    def read_time(self) -> float:
        reading = self._readings[min(self._next_index, len(self._readings) - 1)]
        self._next_index += 1
        return reading


class ScriptedAnswerCache:
    def __init__(
        self,
        find_failure: Exception | None = None,
        store_failure: Exception | None = None,
    ) -> None:
        self._find_failure = find_failure
        self._store_failure = store_failure
        self.found_keys: list[str] = []
        self.stored_keys: list[str] = []
        self.thread_ids: list[int] = []

    def find_answer(self, key: str) -> QAResult | None:
        self.thread_ids.append(threading.get_ident())
        self.found_keys.append(key)
        if self._find_failure is not None:
            raise self._find_failure
        return None

    def store_answer(self, key: str, result: QAResult) -> bool:
        self.stored_keys.append(key)
        if self._store_failure is not None:
            raise self._store_failure
        return True


def build_request(
    question: str = SAMPLE_QUESTION,
    mode: RetrievalMode | None = None,
    session_id: str | None = None,
) -> QueryRequest:
    return QueryRequest(question=question, retrieval_mode=mode, session_id=session_id)


def build_second_context() -> RequestContext:
    return RequestContext(request_id="request-2", trace_id="trace-2")


def build_caching_service(
    harness: ServiceHarness,
    answer_cache: AnswerCache,
    read_clock: SteppingReadClock | None = None,
) -> CachingAnswerService:
    clock = SteppingReadClock([0.0]) if read_clock is None else read_clock
    return CachingAnswerService(
        harness.service,
        answer_cache,
        build_scope(),
        harness.recorder,
        clock.read_time,
    )


def build_redis_backed_cache(
    read_clock: Callable[[], float] = time.monotonic,
) -> tuple[RedisAnswerCache, FakeRedis, FakeServer]:
    client, server = build_fake_redis()
    guarded_caller = build_guarded_caller(read_clock)
    return RedisAnswerCache(client, TTL_SECONDS, guarded_caller), client, server


def build_cache_key(
    question: str = SAMPLE_QUESTION, mode: RetrievalMode | None = None
) -> str:
    return build_answer_cache_key(build_scope(), question, mode)


async def test_caching_service_conforms_to_answer_service_contract() -> None:
    harness = build_service_harness()
    service = build_caching_service(harness, build_redis_backed_cache()[0])
    assert isinstance(service, AnswerService)
    result = await assert_answer_service_conforms(service, SAMPLE_QUESTION)
    assert result.response.status is AnswerStatus.ANSWERED


async def test_miss_calls_the_inner_service_and_stores_the_answer() -> None:
    harness = build_service_harness()
    cache, client, _ = build_redis_backed_cache()
    result = await build_caching_service(harness, cache).answer_question(
        build_request(), build_request_context()
    )
    assert result.response.meta.cache_hit is False
    assert len(harness.retriever.received_requests) == 1
    stored_result = cache.find_answer(build_cache_key())
    assert stored_result == result
    assert 0 < client.ttl(build_cache_key()) <= TTL_SECONDS


async def test_hit_skips_the_inner_service_and_marks_the_cache_hit() -> None:
    harness = build_service_harness()
    cache, _, _ = build_redis_backed_cache()
    service = build_caching_service(harness, cache)
    first_result = await service.answer_question(
        build_request(), build_request_context()
    )
    second_result = await service.answer_question(
        build_request(), build_second_context()
    )
    assert len(harness.retriever.received_requests) == 1
    assert second_result.response.meta.cache_hit is True
    assert second_result.response.answer == first_result.response.answer
    assert second_result.response.citations == first_result.response.citations
    assert second_result.final_context == first_result.final_context


async def test_hit_carries_a_new_request_id_new_trace_id_and_no_token_counts() -> None:
    harness = build_service_harness()
    cache, _, _ = build_redis_backed_cache()
    service = build_caching_service(harness, cache)
    first_result = await service.answer_question(
        build_request(), build_request_context("trace-1")
    )
    second_result = await service.answer_question(
        build_request(), build_second_context()
    )
    assert first_result.response.meta.input_tokens is not None
    meta = second_result.response.meta
    assert second_result.response.request_id == "request-2"
    assert meta.trace_id == "trace-2"
    assert meta.input_tokens is None
    assert meta.output_tokens is None
    assert meta.cost_usd is None
    assert meta.model_name == first_result.response.meta.model_name
    assert meta.prompt_version == first_result.response.meta.prompt_version
    assert meta.retrieval_mode is first_result.response.meta.retrieval_mode


async def test_hit_reports_the_latency_of_this_request() -> None:
    harness = build_service_harness()
    cache, _, _ = build_redis_backed_cache()
    await build_caching_service(harness, cache).answer_question(
        build_request(), build_request_context()
    )
    clock = SteppingReadClock([10.0, 10.0 + HIT_LATENCY_SECONDS])
    result = await build_caching_service(harness, cache, clock).answer_question(
        build_request(), build_second_context()
    )
    assert result.response.meta.latency_ms == pytest.approx(HIT_LATENCY_SECONDS * 1000)


async def test_hit_closes_the_request_trace_with_the_hit_meta() -> None:
    harness = build_service_harness()
    cache, _, _ = build_redis_backed_cache()
    service = build_caching_service(harness, cache)
    await service.answer_question(build_request(), build_request_context("trace-1"))
    harness.recorder.calls.clear()
    harness.recorder.closed_metas.clear()
    result = await service.answer_question(build_request(), build_second_context())
    assert harness.recorder.calls == [("close", "trace-2")]
    assert harness.recorder.closed_metas == [result.response.meta]


async def test_different_mode_does_not_hit() -> None:
    harness = build_service_harness(
        transport=FakeChatTransport(replies=[build_json_reply()] * TWO_RECORDS)
    )
    cache, _, _ = build_redis_backed_cache()
    service = build_caching_service(harness, cache)
    await service.answer_question(
        build_request(mode=RetrievalMode.NAIVE), build_request_context()
    )
    result = await service.answer_question(
        build_request(mode=RetrievalMode.HYBRID), build_second_context()
    )
    assert result.response.meta.cache_hit is False
    assert len(harness.retriever.received_requests) == TWO_RECORDS


async def test_omitted_mode_hits_the_entry_of_the_default_mode() -> None:
    harness = build_service_harness()
    cache, _, _ = build_redis_backed_cache()
    service = build_caching_service(harness, cache)
    await service.answer_question(
        build_request(mode=DEFAULT_TEST_MODE), build_request_context()
    )
    result = await service.answer_question(build_request(), build_second_context())
    assert result.response.meta.cache_hit is True


async def test_question_with_extra_whitespace_hits() -> None:
    harness = build_service_harness()
    cache, _, _ = build_redis_backed_cache()
    service = build_caching_service(harness, cache)
    await service.answer_question(build_request(), build_request_context())
    result = await service.answer_question(
        build_request(f"  {SAMPLE_QUESTION} "), build_second_context()
    )
    assert result.response.meta.cache_hit is True


async def test_error_response_is_returned_but_not_stored() -> None:
    harness = build_service_harness(retriever_failure=RetrievalError("검색 실패"))
    scripted_cache = ScriptedAnswerCache()
    result = await build_caching_service(harness, scripted_cache).answer_question(
        build_request(), build_request_context()
    )
    assert result.response.status is AnswerStatus.ERROR
    assert scripted_cache.stored_keys == []


async def test_abstained_response_is_stored() -> None:
    harness = build_service_harness(chunks=[])
    scripted_cache = ScriptedAnswerCache()
    await build_caching_service(harness, scripted_cache).answer_question(
        build_request(), build_request_context()
    )
    assert scripted_cache.stored_keys == [build_cache_key()]


async def test_cache_calls_run_outside_the_event_loop_thread() -> None:
    harness = build_service_harness()
    scripted_cache = ScriptedAnswerCache()
    await build_caching_service(harness, scripted_cache).answer_question(
        build_request(), build_request_context()
    )
    assert scripted_cache.thread_ids != [threading.get_ident()]


async def test_read_failure_calls_the_inner_service_and_does_not_try_to_write() -> None:
    harness = build_service_harness()
    scripted_cache = ScriptedAnswerCache(find_failure=AnswerCacheReadError("읽기 실패"))
    result = await build_caching_service(harness, scripted_cache).answer_question(
        build_request(), build_request_context()
    )
    assert result.response.status is AnswerStatus.ANSWERED
    assert result.response.meta.cache_hit is False
    assert len(harness.retriever.received_requests) == 1
    assert scripted_cache.stored_keys == []


async def test_write_failure_leaves_the_response_untouched() -> None:
    harness = build_service_harness()
    plain_harness = build_service_harness()
    scripted_cache = ScriptedAnswerCache(
        store_failure=AnswerCacheWriteError("쓰기 실패")
    )
    result = await build_caching_service(harness, scripted_cache).answer_question(
        build_request(), build_request_context()
    )
    plain_result = await plain_harness.service.answer_question(
        build_request(), build_request_context()
    )
    assert scripted_cache.stored_keys == [build_cache_key()]
    assert result.response.answer == plain_result.response.answer
    assert result.response.citations == plain_result.response.citations
    assert result.response.status is plain_result.response.status


@pytest.mark.parametrize(
    "failure",
    [RuntimeError(INTERNAL_DETAIL), OSError(INTERNAL_DETAIL)],
    ids=lambda failure: type(failure).__name__,
)
async def test_unexpected_cache_exceptions_do_not_reach_the_caller(
    failure: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    harness = build_service_harness()
    scripted_cache = ScriptedAnswerCache(find_failure=failure, store_failure=failure)
    result = await build_caching_service(harness, scripted_cache).answer_question(
        build_request(), build_request_context()
    )
    assert result.response.status is AnswerStatus.ANSWERED
    assert f"error={type(failure).__name__}" in caplog.text
    assert "action=find_cached_answer" in caplog.text


async def test_unexpected_write_exception_does_not_reach_the_caller(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    harness = build_service_harness()
    scripted_cache = ScriptedAnswerCache(store_failure=RuntimeError(INTERNAL_DETAIL))
    result = await build_caching_service(harness, scripted_cache).answer_question(
        build_request(), build_request_context()
    )
    assert result.response.status is AnswerStatus.ANSWERED
    assert "action=store_cached_answer" in caplog.text
    assert "error=RuntimeError" in caplog.text


async def test_redis_outage_keeps_the_answer_and_logs_no_credential(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    harness = build_service_harness()
    cache, _, server = build_redis_backed_cache()
    server.connected = False
    result = await build_caching_service(harness, cache).answer_question(
        build_request(), build_request_context()
    )
    assert result.response.status is AnswerStatus.ANSWERED
    assert "error=AnswerCacheConnectionError" in caplog.text
    assert "action=find_cached_answer" in caplog.text
    assert "action=store_cached_answer" not in caplog.text
    assert LEAKED_CREDENTIAL not in caplog.text
    assert SAMPLE_QUESTION not in caplog.text


async def test_cache_works_again_after_the_outage_ends() -> None:
    harness = build_service_harness(
        transport=FakeChatTransport(replies=[build_json_reply()] * TWO_RECORDS)
    )
    clock = AdjustableClock()
    cache, _, server = build_redis_backed_cache(clock.read_time)
    service = build_caching_service(harness, cache)
    server.connected = False
    await service.answer_question(build_request(), build_request_context())
    server.connected = True
    clock.advance(GUARD_COOLDOWN_SECONDS)
    await service.answer_question(build_request(), build_request_context())
    result = await service.answer_question(build_request(), build_second_context())
    assert result.response.meta.cache_hit is True


async def test_session_id_does_not_change_the_cache_key() -> None:
    harness = build_service_harness()
    scripted_cache = ScriptedAnswerCache()
    service = build_caching_service(harness, scripted_cache)
    await service.answer_question(build_request(), build_request_context())
    await service.answer_question(
        build_request(session_id=SESSION_ID), build_request_context()
    )
    assert len(set(scripted_cache.found_keys)) == 1


async def test_hit_with_a_session_id_still_records_the_session_turn() -> None:
    harness = build_service_harness()
    cache, _, _ = build_redis_backed_cache()
    caching_service = build_caching_service(harness, cache)
    recorder = RecordingSessionRecorder()
    service = SessionRecordingAnswerService(
        caching_service, recorder, SteppingClock().read_time
    )
    first_result = await service.answer_question(
        build_request(session_id=SESSION_ID), build_request_context()
    )
    second_result = await service.answer_question(
        build_request(session_id=SESSION_ID), build_second_context()
    )
    assert first_result.response.meta.cache_hit is False
    assert second_result.response.meta.cache_hit is True
    assert len(harness.retriever.received_requests) == 1
    assert len(recorder.recorded) == TWO_RECORDS
    recorded_turns: list[SessionTurn] = [turn for _, turn in recorder.recorded]
    assert [turn.request_id for turn in recorded_turns] == ["request-1", "request-2"]
    assert recorded_turns[1].answer == first_result.response.answer
