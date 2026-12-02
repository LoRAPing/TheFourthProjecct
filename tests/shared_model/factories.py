from datetime import UTC, datetime
from pathlib import Path

from kant4.shared_model.types import (
    AnswerStatus,
    ChatMessage,
    Chunk,
    Citation,
    GenConfig,
    IndexBuildRequest,
    IndexManifest,
    ModelInput,
    ModelRef,
    ModelResponse,
    ModelRole,
    QAResult,
    QueryMeta,
    QueryResponse,
    RetrievalMode,
    RetrievalRequest,
    RetrievalResult,
    RetrievedChunk,
    TokenUsage,
)

DEFAULT_RETRIEVAL_COUNT = 3
DEFAULT_MAX_NEW_TOKENS = 256
DEFAULT_EMBEDDING_DIM = 8
DEFAULT_MAX_CHUNK_TOKENS = 512
DEFAULT_CREATED_AT = datetime(2026, 12, 1, tzinfo=UTC)


def build_chunk() -> Chunk:
    return Chunk(
        chunk_id="doc-1#0",
        doc_id="doc-1",
        source="doc-1.md",
        title="첫 문서",
        pages=(1, 2),
        text="본문",
    )


def build_citation() -> Citation:
    return Citation(source_id="S1", book_id="doc-1", file_name="doc-1.md", page=1)


def build_query_meta() -> QueryMeta:
    return QueryMeta(retrieval_mode=RetrievalMode.NAIVE)


def build_query_response(status: AnswerStatus) -> QueryResponse:
    return QueryResponse(
        request_id="request-1",
        status=status,
        answer="답변",
        reason="이유",
        citations=[build_citation()],
        meta=build_query_meta(),
    )


def build_qa_result() -> QAResult:
    return QAResult(response=build_query_response(AnswerStatus.ANSWERED))


def build_index_build_request() -> IndexBuildRequest:
    return IndexBuildRequest(documents_dir=Path("documents"), index_name="index-1")


def build_index_manifest() -> IndexManifest:
    return IndexManifest(
        index_name="index-1",
        embedder_id="embedder-1",
        embedding_dim=DEFAULT_EMBEDDING_DIM,
        document_count=1,
        chunk_count=1,
        fingerprint="fingerprint-1",
        max_chunk_tokens=DEFAULT_MAX_CHUNK_TOKENS,
        created_at=DEFAULT_CREATED_AT,
    )


def build_retrieval_request() -> RetrievalRequest:
    return RetrievalRequest(
        query="질문", mode=RetrievalMode.NAIVE, k=DEFAULT_RETRIEVAL_COUNT
    )


def build_retrieval_result() -> RetrievalResult:
    return RetrievalResult(
        mode=RetrievalMode.NAIVE,
        k=DEFAULT_RETRIEVAL_COUNT,
        chunks=[RetrievedChunk(rank=1, score=0.5, chunk=build_chunk())],
    )


def build_model_ref() -> ModelRef:
    return ModelRef(role=ModelRole.BASE, model_name="fake-model")


def build_gen_config() -> GenConfig:
    return GenConfig(do_sample=False, max_new_tokens=DEFAULT_MAX_NEW_TOKENS)


def build_model_input() -> ModelInput:
    return ModelInput(
        messages=[ChatMessage(role="user", content="질문")],
        chunks_used=["doc-1#0"],
        prompt_version="v1",
        input_hash="hash-1",
    )


def build_model_response() -> ModelResponse:
    return ModelResponse(
        text="응답", status="completed", token_usage=TokenUsage(input_tokens=1)
    )
