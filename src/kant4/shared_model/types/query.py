from enum import StrEnum
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from kant4.shared_model.types.base import ContractModel
from kant4.shared_model.types.index import Chunk
from kant4.shared_model.types.model import ModelRole
from kant4.shared_model.types.retrieval import RetrievalMode

SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{8,128}$"


class AnswerStatus(StrEnum):
    ANSWERED = "answered"
    NEEDS_CLARIFICATION = "needs_clarification"
    ABSTAINED = "abstained"
    ERROR = "error"


class ErrorCode(StrEnum):
    INDEX_NOT_READY = "index_not_ready"
    RETRIEVAL_FAILED = "retrieval_failed"
    MODEL_TIMEOUT = "model_timeout"
    MODEL_FAILED = "model_failed"
    OUTPUT_INVALID = "output_invalid"
    INGEST_FAILED = "ingest_failed"
    INVALID_INPUT = "invalid_input"
    SESSION_NOT_FOUND = "session_not_found"
    INTERNAL = "internal"


class QueryRequest(ContractModel):
    question: str = Field(max_length=500)
    retrieval_mode: RetrievalMode | None = None
    session_id: str | None = Field(default=None, pattern=SESSION_ID_PATTERN)

    @field_validator("question")
    @classmethod
    def reject_blank_question(cls, question: str) -> str:
        if not question.strip():
            raise ValueError("빈 질문은 허용하지 않는다")
        return question


class Citation(ContractModel):
    source_id: str
    book_id: str
    file_name: str
    page: int | None = Field(default=None, ge=1)


class QueryMeta(ContractModel):
    retrieval_mode: RetrievalMode
    latency_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    cache_hit: bool = False
    trace_id: str | None = None
    model_name: str | None = None
    model_role: ModelRole | None = None
    adapter_commit_sha: str | None = None
    prompt_version: str | None = None


class QueryResponse(ContractModel):
    request_id: str
    status: AnswerStatus
    answer: str
    reason: str
    citations: list[Citation] = Field(default_factory=list[Citation])
    error_code: ErrorCode | None = None
    meta: QueryMeta

    @model_validator(mode="after")
    def ensure_error_code_matches_status(self) -> Self:
        if (self.status is AnswerStatus.ERROR) != (self.error_code is not None):
            raise ValueError("error_code는 status=error 일 때만, 그리고 반드시 가진다")
        return self

    @model_validator(mode="after")
    def ensure_answered_has_citations(self) -> Self:
        if self.status is AnswerStatus.ANSWERED and not self.citations:
            raise ValueError("answered 응답은 출처를 1개 이상 가져야 한다")
        return self


class ContextItem(ContractModel):
    source_id: str
    chunk: Chunk


class QAResult(ContractModel):
    response: QueryResponse
    final_context: list[ContextItem] = Field(default_factory=list[ContextItem])


class ApiError(ContractModel):
    error_code: ErrorCode
    message: str


class HealthResponse(ContractModel):
    status: Literal["ok"] = "ok"
    index_ready: bool
    index_name: str | None = None
    embedder_id: str | None = None
    supported_modes: list[RetrievalMode] = Field(default_factory=list[RetrievalMode])
