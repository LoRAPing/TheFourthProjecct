from pathlib import Path

import pytest

from kant4.shared_model.errors import IngestError, InvalidInputError, RetrievalError
from kant4.shared_model.interfaces import AnswerService, Indexer, Retriever
from kant4.shared_model.types import (
    AnswerStatus,
    ErrorCode,
    IndexBuildRequest,
    IndexManifest,
    IndexProgress,
    QAResult,
    QueryRequest,
    RequestContext,
    RetrievalMode,
    RetrievalRequest,
    RetrievalResult,
)

CONFORMANCE_RETRIEVAL_COUNTS = (1, 3, 50)
EXPECTED_PROGRESS_STAGES = ("parse", "chunk", "embed", "upsert")
CONFORMANCE_REQUEST_ID = "conformance-request"
UNKNOWN_MODE_NAME = "unknown-mode"
SINGLE_DOCUMENT_INDEX_NAME = "single-document"
DUPLICATED_DOCUMENT_INDEX_NAME = "duplicated-document"


def build_conformance_context() -> RequestContext:
    return RequestContext(request_id=CONFORMANCE_REQUEST_ID)


def assert_retrieval_result_follows_contract(
    result: RetrievalResult, mode: RetrievalMode, count: int
) -> None:
    assert result.mode is mode
    assert result.k == count
    assert len(result.chunks) <= count
    assert [item.rank for item in result.chunks] == list(
        range(1, len(result.chunks) + 1)
    )
    chunk_ids = [item.chunk.chunk_id for item in result.chunks]
    assert len(chunk_ids) == len(set(chunk_ids))
    assert result.latency_ms is None or result.latency_ms >= 0


async def assert_retriever_conforms(retriever: Retriever, query: str) -> None:
    assert isinstance(retriever, Retriever)
    assert isinstance(retriever.index, IndexManifest)
    assert set(retriever.supported_modes) <= set(RetrievalMode)
    assert retriever.supported_modes
    for mode in retriever.supported_modes:
        for count in CONFORMANCE_RETRIEVAL_COUNTS:
            result = await retriever.retrieve_chunks(
                RetrievalRequest(query=query, mode=mode, k=count),
                build_conformance_context(),
            )
            assert_retrieval_result_follows_contract(result, mode, count)


async def assert_retriever_rejects_over_limit_query(
    retriever: Retriever, over_limit_query: str
) -> None:
    for mode in retriever.supported_modes:
        with pytest.raises(InvalidInputError):
            await retriever.retrieve_chunks(
                RetrievalRequest(query=over_limit_query, mode=mode, k=1),
                build_conformance_context(),
            )


async def assert_retriever_rejects_unknown_mode(
    retriever: Retriever, query: str
) -> None:
    known_request = RetrievalRequest(query=query, mode=RetrievalMode.NAIVE, k=1)
    unknown_request = known_request.model_copy(update={"mode": UNKNOWN_MODE_NAME})
    with pytest.raises(RetrievalError):
        await retriever.retrieve_chunks(unknown_request, build_conformance_context())


async def assert_retriever_wraps_embedder_failure(
    retriever_with_failing_embedder: Retriever, query: str
) -> None:
    for mode in retriever_with_failing_embedder.supported_modes:
        with pytest.raises(RetrievalError):
            await retriever_with_failing_embedder.retrieve_chunks(
                RetrievalRequest(query=query, mode=mode, k=1),
                build_conformance_context(),
            )


def assert_progress_follows_stage_order(events: list[IndexProgress]) -> None:
    stages = [event.stage for event in events]
    first_positions = [stages.index(stage) for stage in EXPECTED_PROGRESS_STAGES]
    assert first_positions == sorted(first_positions)
    assert all(event.done <= event.total for event in events)


def assert_indexer_conforms(
    indexer: Indexer, documents_dir: Path, index_name: str
) -> IndexManifest:
    assert isinstance(indexer, Indexer)
    assert indexer.get_manifest(index_name) is None
    progress_events: list[IndexProgress] = []
    request = IndexBuildRequest(documents_dir=documents_dir, index_name=index_name)
    manifest = indexer.build_index(request, progress_events.append)
    assert manifest.index_name == index_name
    assert manifest.chunk_count >= 1
    assert manifest.document_count >= 1
    assert manifest.embedder_id
    assert manifest.embedding_dim >= 1
    assert manifest.max_chunk_tokens >= 1
    assert manifest.fingerprint
    assert indexer.get_manifest(index_name) == manifest
    assert_progress_follows_stage_order(progress_events)
    with pytest.raises(IngestError):
        indexer.build_index(request)
    assert indexer.get_manifest(index_name) == manifest
    rebuilt_manifest = indexer.build_index(request.model_copy(update={"rebuild": True}))
    assert rebuilt_manifest.fingerprint == manifest.fingerprint
    assert rebuilt_manifest.chunk_count == manifest.chunk_count
    return rebuilt_manifest


def assert_indexer_merges_duplicate_chunks(
    indexer: Indexer, single_document_dir: Path, duplicated_document_dir: Path
) -> None:
    single_manifest = indexer.build_index(
        IndexBuildRequest(
            documents_dir=single_document_dir,
            index_name=SINGLE_DOCUMENT_INDEX_NAME,
        )
    )
    duplicated_manifest = indexer.build_index(
        IndexBuildRequest(
            documents_dir=duplicated_document_dir,
            index_name=DUPLICATED_DOCUMENT_INDEX_NAME,
        )
    )
    assert duplicated_manifest.chunk_count == single_manifest.chunk_count
    assert duplicated_manifest.document_count == single_manifest.document_count


def assert_indexer_records_failed_document(
    indexer: Indexer, documents_dir: Path, index_name: str, failed_doc_id: str
) -> IndexManifest:
    manifest = indexer.build_index(
        IndexBuildRequest(documents_dir=documents_dir, index_name=index_name)
    )
    assert manifest.chunk_count >= 1
    assert [failure.doc_id for failure in manifest.failures] == [failed_doc_id]
    assert indexer.get_manifest(index_name) == manifest
    return manifest


def assert_citations_point_into_final_context(result: QAResult) -> None:
    items_by_source_id = {item.source_id: item for item in result.final_context}
    for citation in result.response.citations:
        item = items_by_source_id[citation.source_id]
        assert citation.book_id == item.chunk.doc_id
        assert citation.file_name == item.chunk.source
        expected_page = item.chunk.pages[0] if item.chunk.pages else None
        assert citation.page == expected_page


def assert_qa_result_follows_contract(result: QAResult, ctx: RequestContext) -> None:
    response = result.response
    assert response.request_id == ctx.request_id
    assert (response.status is AnswerStatus.ERROR) == (response.error_code is not None)
    assert response.answer
    assert response.reason
    assert response.meta.trace_id == ctx.trace_id
    assert response.meta.cache_hit is False
    assert response.meta.latency_ms is not None
    assert response.meta.latency_ms >= 0
    source_ids = [item.source_id for item in result.final_context]
    assert source_ids == [f"S{number}" for number in range(1, len(source_ids) + 1)]
    if response.status is AnswerStatus.ANSWERED:
        assert response.citations
    if not result.final_context:
        assert response.status in (AnswerStatus.ABSTAINED, AnswerStatus.ERROR)
        assert response.citations == []
    assert_citations_point_into_final_context(result)


async def assert_answer_service_conforms(
    service: AnswerService, question: str
) -> QAResult:
    assert isinstance(service, AnswerService)
    ctx = build_conformance_context()
    result = await service.answer_question(QueryRequest(question=question), ctx)
    assert_qa_result_follows_contract(result, ctx)
    return result


async def assert_answer_service_abstains_on_empty_context(
    service: AnswerService, question: str
) -> QAResult:
    result = await assert_answer_service_conforms(service, question)
    assert result.final_context == []
    assert result.response.status is AnswerStatus.ABSTAINED
    assert result.response.citations == []
    return result


async def assert_answer_service_reports_error(
    service: AnswerService, question: str, expected_code: ErrorCode
) -> QAResult:
    ctx = build_conformance_context()
    result = await service.answer_question(QueryRequest(question=question), ctx)
    assert_qa_result_follows_contract(result, ctx)
    assert result.response.status is AnswerStatus.ERROR
    assert result.response.error_code is expected_code
    assert result.response.citations == []
    return result
