import logging
import threading
from datetime import UTC, datetime

import pytest

from kant4.model_client.transports import FakeChatTransport
from kant4.rag.answering import RagAnswerService, SessionRecordingAnswerService
from kant4.rag.session import SessionDatabaseConnectionError, SessionTurnAppendError
from kant4.shared_model.errors import RetrievalError
from kant4.shared_model.interfaces import AnswerService
from kant4.shared_model.types import (
    AnswerStatus,
    QueryRequest,
    QueryResponse,
    SessionTurn,
)
from tests.rag.builders import (
    SAMPLE_QUESTION,
    build_json_reply,
    build_request_context,
    build_service_harness,
)
from tests.rag.conformance import assert_answer_service_conforms

SESSION_ID = "session-0001"
ASKED_AT = datetime(2026, 12, 1, 9, 30, tzinfo=UTC)
LATER_AT = datetime(2026, 12, 1, 9, 31, tzinfo=UTC)
INTERNAL_DETAIL = "internal-detail-4321"
TWO_QUESTIONS = 2


class RecordingSessionRecorder:
    def __init__(self, failure: Exception | None = None) -> None:
        self._failure = failure
        self.recorded: list[tuple[str, SessionTurn]] = []
        self.recording_thread_ids: list[int] = []

    def append_turn(self, session_id: str, turn: SessionTurn) -> None:
        self.recording_thread_ids.append(threading.get_ident())
        if self._failure is not None:
            raise self._failure
        self.recorded.append((session_id, turn))


class SteppingClock:
    def __init__(self) -> None:
        self._readings = [ASKED_AT, LATER_AT]
        self.read_count = 0

    def read_time(self) -> datetime:
        reading = self._readings[min(self.read_count, len(self._readings) - 1)]
        self.read_count += 1
        return reading


def build_session_request(session_id: str | None = SESSION_ID) -> QueryRequest:
    return QueryRequest(question=SAMPLE_QUESTION, session_id=session_id)


def build_recording_service(
    inner_service: RagAnswerService, recorder: RecordingSessionRecorder
) -> SessionRecordingAnswerService:
    return SessionRecordingAnswerService(
        inner_service, recorder, SteppingClock().read_time
    )


def read_response(result_response: QueryResponse) -> tuple[AnswerStatus, str, str]:
    return result_response.status, result_response.answer, result_response.reason


async def test_session_recording_service_conforms_to_answer_service_contract() -> None:
    harness = build_service_harness()
    service = build_recording_service(harness.service, RecordingSessionRecorder())
    assert isinstance(service, AnswerService)
    result = await assert_answer_service_conforms(service, SAMPLE_QUESTION)
    assert result.response.status is AnswerStatus.ANSWERED


async def test_answered_question_with_a_session_id_is_recorded_once() -> None:
    harness = build_service_harness()
    recorder = RecordingSessionRecorder()
    result = await build_recording_service(harness.service, recorder).answer_question(
        build_session_request(), build_request_context()
    )
    response = result.response
    [(recorded_session_id, turn)] = recorder.recorded
    assert recorded_session_id == SESSION_ID
    assert turn.request_id == response.request_id == "request-1"
    assert turn.question == SAMPLE_QUESTION
    assert turn.status is AnswerStatus.ANSWERED
    assert turn.answer == response.answer
    assert turn.citations == response.citations
    assert turn.retrieval_mode is response.meta.retrieval_mode


async def test_recorded_turn_carries_the_time_the_request_started_in_utc() -> None:
    harness = build_service_harness()
    recorder = RecordingSessionRecorder()
    clock = SteppingClock()
    service = SessionRecordingAnswerService(harness.service, recorder, clock.read_time)
    await service.answer_question(build_session_request(), build_request_context())
    assert clock.read_count == 1
    assert recorder.recorded[0][1].asked_at == ASKED_AT
    assert recorder.recorded[0][1].asked_at.tzinfo == UTC


async def test_default_clock_stamps_the_turn_with_a_utc_time() -> None:
    harness = build_service_harness()
    recorder = RecordingSessionRecorder()
    service = SessionRecordingAnswerService(harness.service, recorder)
    await service.answer_question(build_session_request(), build_request_context())
    asked_at = recorder.recorded[0][1].asked_at
    assert asked_at.tzinfo == UTC


async def test_abstained_answer_is_recorded() -> None:
    harness = build_service_harness(chunks=[])
    recorder = RecordingSessionRecorder()
    await build_recording_service(harness.service, recorder).answer_question(
        build_session_request(), build_request_context()
    )
    assert [turn.status for _, turn in recorder.recorded] == [AnswerStatus.ABSTAINED]


async def test_needs_clarification_answer_is_recorded() -> None:
    reply = build_json_reply(status="needs_clarification", source_ids=())
    harness = build_service_harness(transport=FakeChatTransport(replies=[reply]))
    recorder = RecordingSessionRecorder()
    await build_recording_service(harness.service, recorder).answer_question(
        build_session_request(), build_request_context()
    )
    assert [turn.status for _, turn in recorder.recorded] == [
        AnswerStatus.NEEDS_CLARIFICATION
    ]


async def test_error_response_is_not_recorded() -> None:
    harness = build_service_harness(retriever_failure=RetrievalError("검색 실패"))
    recorder = RecordingSessionRecorder()
    result = await build_recording_service(harness.service, recorder).answer_question(
        build_session_request(), build_request_context()
    )
    assert result.response.status is AnswerStatus.ERROR
    assert recorder.recorded == []
    assert recorder.recording_thread_ids == []


async def test_question_without_a_session_id_is_not_recorded() -> None:
    harness = build_service_harness()
    recorder = RecordingSessionRecorder()
    await build_recording_service(harness.service, recorder).answer_question(
        build_session_request(session_id=None), build_request_context()
    )
    assert recorder.recorded == []
    assert recorder.recording_thread_ids == []


async def test_recording_runs_outside_the_event_loop_thread() -> None:
    harness = build_service_harness()
    recorder = RecordingSessionRecorder()
    await build_recording_service(harness.service, recorder).answer_question(
        build_session_request(), build_request_context()
    )
    assert recorder.recording_thread_ids != [threading.get_ident()]


async def test_result_is_the_one_the_inner_service_would_have_returned() -> None:
    plain_harness = build_service_harness()
    recorded_harness = build_service_harness()
    plain_result = await plain_harness.service.answer_question(
        build_session_request(), build_request_context()
    )
    recorded_result = await build_recording_service(
        recorded_harness.service, RecordingSessionRecorder()
    ).answer_question(build_session_request(), build_request_context())
    assert recorded_result.final_context == plain_result.final_context
    assert read_response(recorded_result.response) == read_response(
        plain_result.response
    )
    assert recorded_result.response.citations == plain_result.response.citations


@pytest.mark.parametrize(
    "failure",
    [
        SessionTurnAppendError("기록 실패"),
        SessionDatabaseConnectionError("연결 실패"),
    ],
    ids=lambda failure: type(failure).__name__,
)
async def test_named_recording_failure_leaves_the_response_untouched_and_is_logged(
    failure: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    harness = build_service_harness()
    recorder = RecordingSessionRecorder(failure)
    result = await build_recording_service(harness.service, recorder).answer_question(
        build_session_request(), build_request_context()
    )
    assert result.response.status is AnswerStatus.ANSWERED
    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 1
    assert "action=record_session_turn" in messages[0]
    assert f"error={type(failure).__name__}" in messages[0]
    assert "request_id=request-1" in messages[0]
    assert SAMPLE_QUESTION not in caplog.text
    assert result.response.answer not in caplog.text
    assert SESSION_ID not in caplog.text


async def test_unexpected_recording_failure_leaves_the_response_untouched_and_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    harness = build_service_harness()
    recorder = RecordingSessionRecorder(RuntimeError(INTERNAL_DETAIL))
    result = await build_recording_service(harness.service, recorder).answer_question(
        build_session_request(), build_request_context()
    )
    assert result.response.status is AnswerStatus.ANSWERED
    [record] = caplog.records
    assert record.levelno == logging.ERROR
    assert "action=record_session_turn" in record.getMessage()
    assert "error=RuntimeError" in record.getMessage()
    assert "request_id=request-1" in record.getMessage()
    assert INTERNAL_DETAIL not in record.getMessage()
    assert record.exc_info is not None
    assert SAMPLE_QUESTION not in record.getMessage()


async def test_recording_failure_does_not_stop_the_next_question_being_recorded() -> (
    None
):
    transport = FakeChatTransport(replies=[build_json_reply(), build_json_reply()])
    harness = build_service_harness(transport=transport)
    failing_recorder = RecordingSessionRecorder(SessionTurnAppendError("기록 실패"))
    service = build_recording_service(harness.service, failing_recorder)
    await service.answer_question(build_session_request(), build_request_context())
    await service.answer_question(build_session_request(), build_request_context())
    assert len(failing_recorder.recording_thread_ids) == TWO_QUESTIONS
