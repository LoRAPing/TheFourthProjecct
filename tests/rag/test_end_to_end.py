from dataclasses import dataclass
from pathlib import Path

import pytest

from kant4.model_client.generation import TransportBackedGenerator
from kant4.model_client.transports import (
    ChatReply,
    ChatTransport,
    FakeChatTransport,
    count_whitespace_tokens,
)
from kant4.rag import assembly
from kant4.rag.assembly import (
    build_grounded_reply,
    create_answer_service,
    create_indexer,
    create_retriever,
)
from kant4.rag.prompting import build_answer_messages, render_chat_template
from kant4.shared_model.errors import IndexNotReadyError, IngestError
from kant4.shared_model.interfaces import AnswerService, Generator, Retriever
from kant4.shared_model.types import (
    AnswerStatus,
    ErrorCode,
    IndexBuildRequest,
    IndexManifest,
    ModelRef,
    ModelRole,
    RetrievalMode,
    RetrievalRequest,
)
from kant4.util import (
    ContextSettings,
    EmbeddingSettings,
    ModelEndpointSettings,
    Settings,
    TransportKind,
)
from tests.model_client.failing_transports import TimeoutChatTransport
from tests.rag.builders import (
    FIXTURE_DOCUMENT_COUNT,
    FIXTURE_DOCUMENTS_DIR,
    FIXTURE_INDEX_NAME,
    SAMPLE_QUESTION,
    build_json_reply,
    build_manifest_for_settings,
    build_query_request,
    build_request_context,
    build_test_settings,
)
from tests.rag.conformance import (
    assert_answer_service_abstains_on_empty_context,
    assert_answer_service_conforms,
    assert_answer_service_reports_error,
    assert_indexer_conforms,
    assert_qa_result_follows_contract,
    assert_retriever_conforms,
)

QUESTION_ON_RETIREMENT_DATE = "소각 예정일은 언제인가요?"
QUESTION_ONLY_PROMPT_TOKENS = count_whitespace_tokens(
    render_chat_template(build_answer_messages(SAMPLE_QUESTION, []))
)
NO_CONTEXT_BUDGET = ContextSettings(
    max_input_tokens=QUESTION_ONLY_PROMPT_TOKENS + 2, reserved_output_tokens=1
)
RETRIEVAL_COUNT = 3
DUPLICATE_BODY_DOC_ID = "마바화학_자기주식소각"
FIRST_BODY_DOC_ID = "가나전자_주식소각결정"


@dataclass(frozen=True)
class Pipeline:
    settings: Settings
    manifest: IndexManifest
    retriever: Retriever
    service: AnswerService


def build_pipeline(tmp_path: Path, settings: Settings | None = None) -> Pipeline:
    pipeline_settings = build_test_settings(tmp_path) if settings is None else settings
    manifest = build_manifest_for_settings(pipeline_settings)
    retriever = create_retriever(pipeline_settings, manifest)
    return Pipeline(
        pipeline_settings,
        manifest,
        retriever,
        create_answer_service(pipeline_settings, retriever),
    )


def install_chat_transport(
    monkeypatch: pytest.MonkeyPatch, transport: ChatTransport
) -> None:
    def create_generator_on_transport(settings: Settings, role: ModelRole) -> Generator:
        return TransportBackedGenerator(
            transport, ModelRef(role=role, model_name="end-to-end-model"), 5.0
        )

    monkeypatch.setattr(
        assembly, "create_answer_generator", create_generator_on_transport
    )


def build_recording_transport() -> FakeChatTransport:
    return FakeChatTransport(reply_rule=build_grounded_reply)


def test_every_default_transport_is_fake_so_no_key_is_needed(tmp_path: Path) -> None:
    settings = build_test_settings(tmp_path)
    transports = {
        settings.embedding.endpoint.transport,
        settings.rerank.endpoint.transport,
        settings.generation.base.endpoint.transport,
        settings.generation.tuned.endpoint.transport,
    }
    assert transports == {TransportKind.FAKE}


@pytest.mark.parametrize("mode", [None, *RetrievalMode])
async def test_question_is_answered_with_citations_and_matching_final_context(
    tmp_path: Path, mode: RetrievalMode | None
) -> None:
    pipeline = build_pipeline(tmp_path)
    result = await pipeline.service.answer_question(
        build_query_request(mode=mode), build_request_context()
    )
    assert result.response.status is AnswerStatus.ANSWERED
    assert result.response.citations
    assert result.final_context
    assert_qa_result_follows_contract(result, build_request_context())
    cited_source_ids = {citation.source_id for citation in result.response.citations}
    assert cited_source_ids <= {item.source_id for item in result.final_context}


@pytest.mark.parametrize("mode", list(RetrievalMode))
async def test_final_context_is_the_retrieved_chunks_in_retrieval_order(
    tmp_path: Path, mode: RetrievalMode
) -> None:
    pipeline = build_pipeline(tmp_path)
    retrieval_request = RetrievalRequest(
        query=SAMPLE_QUESTION, mode=mode, k=pipeline.settings.retrieval.default_count
    )
    retrieved = await pipeline.retriever.retrieve_chunks(
        retrieval_request, build_request_context()
    )
    result = await pipeline.service.answer_question(
        build_query_request(mode=mode), build_request_context()
    )
    assert [item.chunk for item in result.final_context] == [
        item.chunk for item in retrieved.chunks
    ]


async def test_final_context_is_what_the_model_actually_received(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transport = build_recording_transport()
    install_chat_transport(monkeypatch, transport)
    pipeline = build_pipeline(tmp_path)
    result = await pipeline.service.answer_question(
        build_query_request(), build_request_context()
    )
    sent_user_text = transport.received_requests[0].messages[-1].content
    assert len(transport.received_requests) == 1
    for item in result.final_context:
        assert f"[{item.source_id}] {item.chunk.source}" in sent_user_text
        assert item.chunk.text in sent_user_text
    assert SAMPLE_QUESTION in sent_user_text


async def test_citation_names_the_document_of_the_first_source(tmp_path: Path) -> None:
    pipeline = build_pipeline(tmp_path)
    result = await pipeline.service.answer_question(
        build_query_request(), build_request_context()
    )
    first_chunk = result.final_context[0].chunk
    assert [
        (citation.source_id, citation.book_id, citation.file_name)
        for citation in result.response.citations
    ] == [("S1", first_chunk.doc_id, first_chunk.source)]


async def test_retrieved_context_holds_the_chunk_with_the_asked_value(
    tmp_path: Path,
) -> None:
    pipeline = build_pipeline(tmp_path)
    result = await pipeline.service.answer_question(
        build_query_request(QUESTION_ON_RETIREMENT_DATE, RetrievalMode.HYBRID),
        build_request_context(),
    )
    assert any("2025-07-31" in item.chunk.text for item in result.final_context)


async def test_services_conform_to_contract_on_built_index(tmp_path: Path) -> None:
    pipeline = build_pipeline(tmp_path)
    await assert_retriever_conforms(pipeline.retriever, SAMPLE_QUESTION)
    result = await assert_answer_service_conforms(pipeline.service, SAMPLE_QUESTION)
    assert result.response.status is AnswerStatus.ANSWERED


def test_indexer_built_from_settings_conforms_to_indexer_contract(
    tmp_path: Path,
) -> None:
    settings = build_test_settings(tmp_path)
    assert_indexer_conforms(
        create_indexer(settings), FIXTURE_DOCUMENTS_DIR, "contract-index"
    )


def test_index_written_by_one_indexer_is_read_by_a_new_one(tmp_path: Path) -> None:
    settings = build_test_settings(tmp_path)
    manifest = build_manifest_for_settings(settings)
    assert create_indexer(settings).get_manifest(FIXTURE_INDEX_NAME) == manifest


async def test_retriever_serves_index_written_before_it_was_created(
    tmp_path: Path,
) -> None:
    settings = build_test_settings(tmp_path)
    manifest = create_indexer(settings).get_manifest(FIXTURE_INDEX_NAME)
    assert manifest is None
    written_manifest = build_manifest_for_settings(settings)
    retriever = create_retriever(settings, written_manifest)
    result = await retriever.retrieve_chunks(
        RetrievalRequest(
            query=SAMPLE_QUESTION, mode=RetrievalMode.NAIVE, k=RETRIEVAL_COUNT
        ),
        build_request_context(),
    )
    assert len(result.chunks) == RETRIEVAL_COUNT


def test_same_index_name_needs_rebuild_flag_to_be_overwritten(tmp_path: Path) -> None:
    settings = build_test_settings(tmp_path)
    first_manifest = build_manifest_for_settings(settings)
    request = IndexBuildRequest(
        documents_dir=settings.index.documents_directory, index_name=FIXTURE_INDEX_NAME
    )
    indexer = create_indexer(settings)
    with pytest.raises(IngestError, match="rebuild"):
        indexer.build_index(request)
    rebuilt_manifest = indexer.build_index(request.model_copy(update={"rebuild": True}))
    assert rebuilt_manifest.fingerprint == first_manifest.fingerprint
    assert indexer.get_manifest(FIXTURE_INDEX_NAME) == rebuilt_manifest


async def test_rebuilt_index_keeps_serving_answers(tmp_path: Path) -> None:
    pipeline = build_pipeline(tmp_path)
    create_indexer(pipeline.settings).build_index(
        IndexBuildRequest(
            documents_dir=pipeline.settings.index.documents_directory,
            index_name=FIXTURE_INDEX_NAME,
            rebuild=True,
        )
    )
    result = await pipeline.service.answer_question(
        build_query_request(), build_request_context()
    )
    assert result.response.status is AnswerStatus.ANSWERED


async def test_documents_with_same_body_are_merged_into_the_first_document(
    tmp_path: Path,
) -> None:
    pipeline = build_pipeline(tmp_path)
    merged_count = pipeline.manifest.params["merged_duplicate_chunk_count"]
    assert isinstance(merged_count, int)
    assert merged_count >= 1
    result = await pipeline.retriever.retrieve_chunks(
        RetrievalRequest(query="소각 예정금액 이사회", mode=RetrievalMode.HYBRID, k=50),
        build_request_context(),
    )
    retrieved_doc_ids = {item.chunk.doc_id for item in result.chunks}
    assert FIRST_BODY_DOC_ID in retrieved_doc_ids
    assert DUPLICATE_BODY_DOC_ID not in retrieved_doc_ids
    assert pipeline.manifest.document_count == FIXTURE_DOCUMENT_COUNT - 1
    assert pipeline.manifest.failures == []


async def test_empty_context_abstains_without_calling_the_chat_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transport = build_recording_transport()
    install_chat_transport(monkeypatch, transport)
    settings = build_test_settings(tmp_path, context_settings=NO_CONTEXT_BUDGET)
    pipeline = build_pipeline(tmp_path, settings)
    await assert_answer_service_abstains_on_empty_context(
        pipeline.service, SAMPLE_QUESTION
    )
    assert transport.received_requests == []


async def test_source_id_outside_the_context_is_reported_as_output_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_chat_transport(
        monkeypatch, FakeChatTransport(replies=[build_json_reply(source_ids=("S99",))])
    )
    pipeline = build_pipeline(tmp_path)
    result = await assert_answer_service_reports_error(
        pipeline.service, SAMPLE_QUESTION, ErrorCode.OUTPUT_INVALID
    )
    assert result.final_context


async def test_model_timeout_is_reported_as_model_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_chat_transport(monkeypatch, TimeoutChatTransport())
    pipeline = build_pipeline(tmp_path)
    await assert_answer_service_reports_error(
        pipeline.service, SAMPLE_QUESTION, ErrorCode.MODEL_TIMEOUT
    )


async def test_chat_model_answer_that_abstains_has_no_citation_requirement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reply = ChatReply(
        text=build_json_reply(status="abstained", source_ids=()).text,
        input_tokens=10,
        output_tokens=5,
    )
    install_chat_transport(monkeypatch, FakeChatTransport(replies=[reply]))
    pipeline = build_pipeline(tmp_path)
    result = await assert_answer_service_conforms(pipeline.service, SAMPLE_QUESTION)
    assert result.response.status is AnswerStatus.ABSTAINED


def test_index_built_with_other_embedder_is_not_ready_for_current_settings(
    tmp_path: Path,
) -> None:
    settings = build_test_settings(tmp_path)
    manifest = build_manifest_for_settings(settings)
    other_embedding = EmbeddingSettings(
        endpoint=ModelEndpointSettings(model_name="another-embedding"),
        max_input_tokens=settings.embedding.max_input_tokens,
    )
    other_settings = settings.model_copy(update={"embedding": other_embedding})
    with pytest.raises(IndexNotReadyError):
        create_retriever(other_settings, manifest)
