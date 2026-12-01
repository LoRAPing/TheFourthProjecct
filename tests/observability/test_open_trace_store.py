import threading

import pytest

from kant4.observability import TraceNotOpenError
from kant4.observability.open_trace_store import OpenTrace, OpenTraceStore
from tests.observability.fakes import FakeTraceClient

THREAD_COUNT = 8
TRACES_PER_THREAD = 100


def build_open_trace(request_id: str) -> OpenTrace:
    root = FakeTraceClient().start_root_span("trace", "qa-query", "질문", {})
    return OpenTrace(request_id, root)


def test_find_open_trace_returns_the_added_trace() -> None:
    store = OpenTraceStore()
    open_trace = build_open_trace("request-1")
    store.add_open_trace("trace-1", open_trace)
    assert store.find_open_trace("trace-1") is open_trace
    assert store.count_open_traces() == 1


def test_find_open_trace_raises_trace_not_open_error_for_unknown_id() -> None:
    with pytest.raises(TraceNotOpenError) as raised:
        OpenTraceStore().find_open_trace("unknown-trace")
    assert "unknown-trace" in raised.value.message


def test_remove_open_trace_returns_the_trace_and_forgets_it() -> None:
    store = OpenTraceStore()
    open_trace = build_open_trace("request-1")
    store.add_open_trace("trace-1", open_trace)
    assert store.remove_open_trace("trace-1") is open_trace
    assert store.count_open_traces() == 0
    with pytest.raises(TraceNotOpenError):
        store.find_open_trace("trace-1")


def test_remove_open_trace_raises_trace_not_open_error_when_removed_twice() -> None:
    store = OpenTraceStore()
    store.add_open_trace("trace-1", build_open_trace("request-1"))
    store.remove_open_trace("trace-1")
    with pytest.raises(TraceNotOpenError):
        store.remove_open_trace("trace-1")


def add_and_remove_traces(store: OpenTraceStore, thread_index: int) -> None:
    for trace_index in range(TRACES_PER_THREAD):
        trace_id = f"trace-{thread_index}-{trace_index}"
        store.add_open_trace(trace_id, build_open_trace(trace_id))
        store.remove_open_trace(trace_id)


def test_store_stays_consistent_when_threads_add_and_remove_traces() -> None:
    store = OpenTraceStore()
    threads = [
        threading.Thread(target=add_and_remove_traces, args=(store, thread_index))
        for thread_index in range(THREAD_COUNT)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert store.count_open_traces() == 0
