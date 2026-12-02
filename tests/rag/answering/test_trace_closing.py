import asyncio
import logging
import threading

import pytest

from kant4.model_client.generation import TransportBackedGenerator
from kant4.model_client.transports import count_whitespace_tokens
from kant4.rag.answering import AnswerDefaults, CachingAnswerService, RagAnswerService
from kant4.rag.context import ContextAssembler, TokenBudget
from kant4.shared_model.errors import RetrievalError
from kant4.shared_model.types import GenConfig, QAResult, QueryMeta
from tests.model_client.builders import TEST_TIMEOUT_SECONDS, build_chat_model_ref
from tests.rag.answering.test_caching import ScriptedAnswerCache, build_request
from tests.rag.builders import (
    DEFAULT_CONTEXT_TOKEN_LIMIT,
    DEFAULT_TEST_MODE,
    DEFAULT_TEST_RETRIEVAL_COUNT,
    GEN_MAX_NEW_TOKENS,
    RecordingTraceRecorder,
    ServiceHarness,
    build_request_context,
    build_service_harness,
)
from tests.rag.cache.builders import build_scope

TRACE_ID = "trace-1"
SERVICE_HANG_SECONDS = 3600
THREAD_WAIT_SECONDS = 5


class BrokenCloseRecorder(RecordingTraceRecorder):
    def __init__(self, failure: Exception) -> None:
        super().__init__()
        self._failure = failure
        self.close_count = 0

    def close_request_trace(self, trace_id: str | None, meta: QueryMeta) -> None:
        self.close_count += 1
        raise self._failure


class BlockingAnswerCache:
    def __init__(self) -> None:
        self.lookup_started = threading.Event()
        self.release_lookup = threading.Event()

    def find_answer(self, key: str) -> QAResult | None:
        self.lookup_started.set()
        self.release_lookup.wait(THREAD_WAIT_SECONDS)
        return None

    def store_answer(self, key: str, result: QAResult) -> bool:
        return True


async def hang_forever(*arguments: object) -> None:
    await asyncio.sleep(SERVICE_HANG_SECONDS)


def build_harness_with_recorder(recorder: RecordingTraceRecorder) -> ServiceHarness:
    base_harness = build_service_harness()
    service = RagAnswerService(
        base_harness.retriever,
        TransportBackedGenerator(
            base_harness.transport, build_chat_model_ref(), TEST_TIMEOUT_SECONDS
        ),
        ContextAssembler(
            TokenBudget(DEFAULT_CONTEXT_TOKEN_LIMIT + 1, reserved_output_tokens=1),
            count_whitespace_tokens,
        ),
        recorder,
        AnswerDefaults(
            retrieval_mode=DEFAULT_TEST_MODE,
            retrieval_count=DEFAULT_TEST_RETRIEVAL_COUNT,
            gen_config=GenConfig(do_sample=False, max_new_tokens=GEN_MAX_NEW_TOKENS),
        ),
    )
    return ServiceHarness(
        service, base_harness.transport, recorder, base_harness.retriever
    )


def count_closed_traces(harness: ServiceHarness) -> int:
    return len(harness.recorder.closed_metas)


async def cancel_task_after_it_starts(task: asyncio.Task[QAResult]) -> None:
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_cancelling_a_request_closes_its_trace_once_and_keeps_the_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = build_service_harness()
    monkeypatch.setattr(harness.retriever, "retrieve_chunks", hang_forever)
    task = asyncio.create_task(
        harness.service.answer_question(
            build_request(), build_request_context(TRACE_ID)
        )
    )
    await cancel_task_after_it_starts(task)
    assert count_closed_traces(harness) == 1
    assert harness.recorder.closed_metas[0].trace_id == TRACE_ID


async def test_a_normal_answer_closes_its_trace_exactly_once() -> None:
    harness = build_service_harness()
    await harness.service.answer_question(
        build_request(), build_request_context(TRACE_ID)
    )
    assert count_closed_traces(harness) == 1


async def test_an_error_answer_closes_its_trace_exactly_once() -> None:
    harness = build_service_harness(retriever_failure=RetrievalError("failed"))
    await harness.service.answer_question(
        build_request(), build_request_context(TRACE_ID)
    )
    assert count_closed_traces(harness) == 1


async def test_a_trace_that_fails_to_close_does_not_break_the_answer(
    caplog: pytest.LogCaptureFixture,
) -> None:
    recorder = BrokenCloseRecorder(RuntimeError("langfuse down"))
    harness = build_harness_with_recorder(recorder)
    service = harness.service
    caplog.set_level(logging.WARNING)
    result = await service.answer_question(
        build_request(), build_request_context(TRACE_ID)
    )
    assert result.response.answer
    assert recorder.close_count == 1
    assert "action=close_request_trace error=RuntimeError" in caplog.text


async def test_a_trace_that_fails_to_close_does_not_hide_the_cancellation(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    recorder = BrokenCloseRecorder(RuntimeError("langfuse down"))
    harness = build_harness_with_recorder(recorder)
    service = harness.service
    monkeypatch.setattr(harness.retriever, "retrieve_chunks", hang_forever)
    caplog.set_level(logging.WARNING)
    task = asyncio.create_task(
        service.answer_question(build_request(), build_request_context(TRACE_ID))
    )
    await cancel_task_after_it_starts(task)
    assert recorder.close_count == 1
    assert "action=close_request_trace error=RuntimeError" in caplog.text


async def test_cancelling_during_the_cache_lookup_closes_the_trace_once() -> None:
    harness = build_service_harness()
    blocking_cache = BlockingAnswerCache()
    service = CachingAnswerService(
        harness.service, blocking_cache, build_scope(), harness.recorder
    )
    task = asyncio.create_task(
        service.answer_question(build_request(), build_request_context(TRACE_ID))
    )
    while not blocking_cache.lookup_started.is_set():
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    blocking_cache.release_lookup.set()
    assert count_closed_traces(harness) == 1
    assert harness.recorder.closed_metas[0].trace_id == TRACE_ID
    assert harness.retriever.received_requests == []


async def test_a_cache_miss_closes_the_trace_once_through_the_inner_service() -> None:
    harness = build_service_harness()
    service = CachingAnswerService(
        harness.service, ScriptedAnswerCache(), build_scope(), harness.recorder
    )
    await service.answer_question(build_request(), build_request_context(TRACE_ID))
    assert count_closed_traces(harness) == 1


async def test_cancelling_after_a_cache_miss_closes_the_trace_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = build_service_harness()
    monkeypatch.setattr(harness.retriever, "retrieve_chunks", hang_forever)
    service = CachingAnswerService(
        harness.service, ScriptedAnswerCache(), build_scope(), harness.recorder
    )
    task = asyncio.create_task(
        service.answer_question(build_request(), build_request_context(TRACE_ID))
    )
    for _ in range(10):
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert count_closed_traces(harness) == 1
