import re

from kant4.app.request_context import RequestContextFactory, generate_request_id
from kant4.observability import NoopTraceRecorder
from kant4.shared_model.interfaces import TraceRecorder
from tests.app.builders import StaticTraceRecorder

HEX_REQUEST_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
SAMPLE_COUNT = 50
SAMPLE_QUESTION = "배송 지연 보상은 어떻게 받나요?"


def test_generate_request_id_returns_uuid4_hex() -> None:
    assert HEX_REQUEST_ID_PATTERN.fullmatch(generate_request_id())


def test_generate_request_id_returns_different_value_each_call() -> None:
    assert len({generate_request_id() for _ in range(SAMPLE_COUNT)}) == SAMPLE_COUNT


def test_open_request_context_takes_trace_id_from_the_recorder() -> None:
    recorder = StaticTraceRecorder("trace-42")
    context = RequestContextFactory(recorder).open_request_context(SAMPLE_QUESTION)
    assert context.trace_id == "trace-42"
    assert HEX_REQUEST_ID_PATTERN.fullmatch(context.request_id)


def test_open_request_context_opens_one_trace_with_request_id_and_question() -> None:
    recorder = StaticTraceRecorder("trace-42")
    context = RequestContextFactory(recorder).open_request_context(SAMPLE_QUESTION)
    assert recorder.opened == [(context.request_id, SAMPLE_QUESTION)]


def test_open_request_context_keeps_going_without_trace_id() -> None:
    context = RequestContextFactory(StaticTraceRecorder(None)).open_request_context(
        SAMPLE_QUESTION
    )
    assert context.trace_id is None
    assert context.request_id


def test_open_request_context_works_with_the_noop_recorder() -> None:
    recorder = NoopTraceRecorder()
    assert isinstance(recorder, TraceRecorder)
    context = RequestContextFactory(recorder).open_request_context(SAMPLE_QUESTION)
    assert context.trace_id is None


def test_open_request_context_gives_each_question_its_own_request_id() -> None:
    factory = RequestContextFactory(StaticTraceRecorder("trace-42"))
    first_context = factory.open_request_context(SAMPLE_QUESTION)
    second_context = factory.open_request_context(SAMPLE_QUESTION)
    assert first_context.request_id != second_context.request_id
