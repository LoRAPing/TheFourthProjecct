import pytest
from pydantic import ValidationError

from kant4.shared_model.types import (
    SESSION_ID_PATTERN,
    AnswerStatus,
    ApiError,
    Citation,
    ContextItem,
    ErrorCode,
    HealthResponse,
    QAResult,
    QueryMeta,
    QueryRequest,
    QueryResponse,
    RetrievalMode,
)
from tests.shared_model.factories import (
    build_chunk,
    build_citation,
    build_qa_result,
    build_query_meta,
    build_query_response,
)

MAXIMUM_QUESTION_LENGTH = 500
VALID_SESSION_ID = "session-0001"
SHORT_SESSION_ID = "short"
UNSAFE_SESSION_ID = "session 0001/../"


def test_answer_status_enumerates_expected_values() -> None:
    assert [status.value for status in AnswerStatus] == [
        "answered",
        "needs_clarification",
        "abstained",
        "error",
    ]


def test_error_code_enumerates_expected_values() -> None:
    assert [code.value for code in ErrorCode] == [
        "index_not_ready",
        "retrieval_failed",
        "model_timeout",
        "model_failed",
        "output_invalid",
        "ingest_failed",
        "invalid_input",
        "session_not_found",
        "internal",
    ]


def test_query_request_accepts_question_at_maximum_length() -> None:
    question = "가" * MAXIMUM_QUESTION_LENGTH
    assert QueryRequest(question=question).question == question


def test_query_request_rejects_question_over_maximum_length() -> None:
    with pytest.raises(ValidationError):
        QueryRequest(question="가" * (MAXIMUM_QUESTION_LENGTH + 1))


@pytest.mark.parametrize("question", ["", " ", "\n\t "])
def test_query_request_rejects_blank_question(question: str) -> None:
    with pytest.raises(ValidationError):
        QueryRequest(question=question)


def test_query_request_defaults_optional_fields_to_none() -> None:
    request = QueryRequest(question="질문")
    assert request.retrieval_mode is None
    assert request.session_id is None


def test_query_request_keeps_retrieval_mode() -> None:
    request = QueryRequest(question="질문", retrieval_mode=RetrievalMode.HYBRID_RERANK)
    assert request.retrieval_mode is RetrievalMode.HYBRID_RERANK


def test_query_request_accepts_valid_session_id() -> None:
    assert QueryRequest(question="질문", session_id=VALID_SESSION_ID).session_id == (
        VALID_SESSION_ID
    )


@pytest.mark.parametrize("session_id", [SHORT_SESSION_ID, UNSAFE_SESSION_ID, ""])
def test_query_request_rejects_invalid_session_id(session_id: str) -> None:
    with pytest.raises(ValidationError):
        QueryRequest(question="질문", session_id=session_id)


def test_session_id_pattern_is_exposed() -> None:
    assert SESSION_ID_PATTERN.startswith("^")
    assert SESSION_ID_PATTERN.endswith("$")


def test_citation_defaults_page_to_none() -> None:
    citation = Citation(source_id="S1", book_id="doc-1", file_name="doc-1.md")
    assert citation.page is None


def test_citation_rejects_page_below_one() -> None:
    with pytest.raises(ValidationError):
        Citation(source_id="S1", book_id="doc-1", file_name="doc-1.md", page=0)


def test_query_meta_defaults_optional_fields() -> None:
    meta = QueryMeta(retrieval_mode=RetrievalMode.NAIVE)
    assert meta.cache_hit is False
    assert meta.latency_ms is None
    assert meta.trace_id is None
    assert meta.model_name is None
    assert meta.model_role is None
    assert meta.adapter_commit_sha is None
    assert meta.prompt_version is None


@pytest.mark.parametrize(
    "status",
    [AnswerStatus.NEEDS_CLARIFICATION, AnswerStatus.ABSTAINED],
)
def test_query_response_accepts_non_answer_status_without_citations(
    status: AnswerStatus,
) -> None:
    response = QueryResponse(
        request_id="request-1",
        status=status,
        answer="답변",
        meta=build_query_meta(),
    )
    assert response.citations == []
    assert response.error_code is None


def test_query_response_accepts_answered_with_citation() -> None:
    response = build_query_response(AnswerStatus.ANSWERED)
    assert response.citations == [build_citation()]


def test_query_response_rejects_answered_without_citations() -> None:
    with pytest.raises(ValidationError, match="출처"):
        QueryResponse(
            request_id="request-1",
            status=AnswerStatus.ANSWERED,
            answer="답변",
            meta=build_query_meta(),
        )


def test_query_response_requires_error_code_for_error_status() -> None:
    with pytest.raises(ValidationError, match="error_code"):
        QueryResponse(
            request_id="request-1",
            status=AnswerStatus.ERROR,
            answer="오류",
            meta=build_query_meta(),
        )


def test_query_response_accepts_error_status_with_error_code() -> None:
    response = QueryResponse(
        request_id="request-1",
        status=AnswerStatus.ERROR,
        answer="오류",
        error_code=ErrorCode.MODEL_TIMEOUT,
        meta=build_query_meta(),
    )
    assert response.error_code is ErrorCode.MODEL_TIMEOUT


@pytest.mark.parametrize(
    "status",
    [
        AnswerStatus.ANSWERED,
        AnswerStatus.NEEDS_CLARIFICATION,
        AnswerStatus.ABSTAINED,
    ],
)
def test_query_response_rejects_error_code_on_non_error_status(
    status: AnswerStatus,
) -> None:
    with pytest.raises(ValidationError, match="error_code"):
        QueryResponse(
            request_id="request-1",
            status=status,
            answer="답변",
            citations=[build_citation()],
            error_code=ErrorCode.INTERNAL,
            meta=build_query_meta(),
        )


def test_context_item_keeps_source_id_and_chunk() -> None:
    item = ContextItem(source_id="S1", chunk=build_chunk())
    assert (item.source_id, item.chunk) == ("S1", build_chunk())


def test_qa_result_defaults_final_context_to_empty() -> None:
    assert build_qa_result().final_context == []


def test_qa_result_keeps_final_context() -> None:
    item = ContextItem(source_id="S1", chunk=build_chunk())
    result = QAResult(
        response=build_query_response(AnswerStatus.ANSWERED), final_context=[item]
    )
    assert result.final_context == [item]


def test_api_error_requires_error_code_and_message() -> None:
    error = ApiError(error_code=ErrorCode.SESSION_NOT_FOUND, message="세션 없음")
    assert error.error_code is ErrorCode.SESSION_NOT_FOUND
    with pytest.raises(ValidationError):
        ApiError.model_validate({"message": "세션 없음"})


def test_health_response_defaults_optional_fields() -> None:
    health = HealthResponse(index_ready=False)
    assert health.status == "ok"
    assert health.index_name is None
    assert health.embedder_id is None
    assert health.supported_modes == []


def test_health_response_rejects_status_other_than_ok() -> None:
    with pytest.raises(ValidationError):
        HealthResponse.model_validate({"status": "down", "index_ready": True})


def test_query_response_dump_has_no_reason_key() -> None:
    response = build_query_response(AnswerStatus.ANSWERED)
    assert "reason" not in response.model_dump()


def test_query_response_rejects_reason_field() -> None:
    payload = build_query_response(AnswerStatus.ANSWERED).model_dump()
    payload["reason"] = "이유"
    with pytest.raises(ValidationError, match="reason"):
        QueryResponse.model_validate(payload)
