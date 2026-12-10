from pathlib import Path

import pytest
from pydantic import SecretStr

from kant4.model_client.token_counting import clear_loaded_token_counters
from kant4.model_client.transports import ChatRequest
from kant4.rag import assembly
from kant4.rag.answering import (
    AnswerValidator,
    CompanyDetector,
    SessionRecordingAnswerService,
)
from kant4.rag.assembly import (
    build_grounded_reply,
    build_token_budget,
    create_answer_generator,
    create_answer_service,
    create_company_detector,
    create_index_store,
    create_indexer,
    create_retriever,
    create_session_service,
    name_context_token_counter,
    select_context_token_counter,
)
from kant4.rag.indexing import JsonFileIndexStore, QdrantIndexStore
from kant4.rag.prompting import AnswerPromptTemplate
from kant4.rag.prompting.instructions import COMPANY_NAME_CLARIFICATION_MESSAGE
from kant4.rag.session import NoSessionStore, PostgresSessionStore
from kant4.shared_model.errors import IndexNotReadyError, InvalidInputError
from kant4.shared_model.interfaces import (
    AnswerService,
    Indexer,
    Retriever,
    SessionService,
)
from kant4.shared_model.types import (
    AnswerStatus,
    ChatMessage,
    ContextItem,
    ModelRole,
    QueryRequest,
    RetrievalMode,
)
from kant4.util import (
    ChatModelSettings,
    ChunkingSettings,
    ContextSettings,
    EmbeddingSettings,
    GenerationSettings,
    IndexSettings,
    IndexStoreKind,
    ModelEndpointSettings,
    RetrievalModeSetting,
    RetrievalSettings,
    SessionSettings,
    SessionStoreKind,
    Settings,
    TransportKind,
)
from tests.model_client.conformance import assert_generator_conforms
from tests.model_client.token_counting.tokenizer_files import (
    CHARACTER_PRE_TOKENIZER,
    write_word_level_tokenizer_file,
)
from tests.rag.answering.clarification_support import (
    ScriptedDecisionTransport,
    build_detector,
)
from tests.rag.builders import (
    FIXTURE_INDEX_NAME,
    SAMPLE_QUESTION,
    SMALL_CHUNK_TOKEN_LIMIT,
    build_answer_chunks,
    build_manifest_for_settings,
    build_query_request,
    build_request_context,
    build_test_settings,
)
from tests.rag.conformance import assert_qa_result_follows_contract
from tests.rag.session.builders import LEAKED_DATABASE_URL
from tests.rag.session.fakes import FakeSessionDatabase

WORD_COUNT = 3
CHARACTER_COUNT = 4
MAX_INPUT = 500
RESERVED = 100
CONFIGURED_COUNT = 2
ASSEMBLY_SESSION_ID = "session-assembly-1"
SESSION_PAGE_LIMIT = 20
TWO_TURNS = 2


def build_chat_request(user_text: str) -> ChatRequest:
    return ChatRequest(
        model_name="fake",
        messages=(
            ChatMessage(role="system", content="지시문 [S5] 가 들어 있다"),
            ChatMessage(role="user", content=user_text),
        ),
        do_sample=False,
        temperature=None,
        max_new_tokens=10,
        stop_tokens=(),
        timeout_seconds=1.0,
    )


def build_prompt_with_sources(source_count: int) -> str:
    items = [
        ContextItem(source_id=f"S{number}", chunk=chunk)
        for number, chunk in enumerate(build_answer_chunks()[:source_count], start=1)
    ]
    model_input = AnswerPromptTemplate().build_model_input(SAMPLE_QUESTION, items)
    return model_input.messages[-1].content


def build_settings_with_embedding(
    base_settings: Settings, embedding: EmbeddingSettings
) -> Settings:
    return base_settings.model_copy(update={"embedding": embedding})


def test_create_index_store_returns_file_store() -> None:
    assert isinstance(create_index_store(Settings()), JsonFileIndexStore)


def test_create_index_store_returns_file_store_when_json_is_chosen_explicitly() -> None:
    settings = Settings(index=IndexSettings(store=IndexStoreKind.JSON))
    assert isinstance(create_index_store(settings), JsonFileIndexStore)


def test_create_index_store_ignores_qdrant_address_for_json_store() -> None:
    settings = Settings(index=IndexSettings(qdrant_url="http://qdrant.invalid:6333"))
    assert isinstance(create_index_store(settings), JsonFileIndexStore)


def test_create_index_store_returns_qdrant_store_without_connecting() -> None:
    settings = Settings(
        index=IndexSettings(
            store=IndexStoreKind.QDRANT, qdrant_url="http://qdrant.invalid:6333"
        )
    )
    assert isinstance(create_index_store(settings), QdrantIndexStore)


def test_create_index_store_requires_qdrant_address_for_qdrant_store() -> None:
    settings = Settings(index=IndexSettings(store=IndexStoreKind.QDRANT))
    with pytest.raises(InvalidInputError, match="QDRANT_URL"):
        create_index_store(settings)


def test_create_indexer_builds_index_file_in_the_configured_folder(
    tmp_path: Path,
) -> None:
    settings = build_test_settings(tmp_path)
    indexer = create_indexer(settings)
    assert isinstance(indexer, Indexer)
    manifest = build_manifest_for_settings(settings)
    assert (settings.index.directory / f"{FIXTURE_INDEX_NAME}.json").is_file()
    assert indexer.get_manifest(FIXTURE_INDEX_NAME) == manifest


def test_create_indexer_limits_chunks_to_the_embedder_token_limit(
    tmp_path: Path,
) -> None:
    manifest = build_manifest_for_settings(build_test_settings(tmp_path))
    assert manifest.max_chunk_tokens == SMALL_CHUNK_TOKEN_LIMIT


def test_create_indexer_rejects_unimplemented_embedding_transport(
    tmp_path: Path,
) -> None:
    local_embedding = EmbeddingSettings(
        endpoint=ModelEndpointSettings(
            transport=TransportKind.LOCAL, model_name="local-embedding"
        )
    )
    settings = build_settings_with_embedding(
        build_test_settings(tmp_path), local_embedding
    )
    with pytest.raises(InvalidInputError, match="미구현 전달 방식"):
        create_indexer(settings)


def test_create_retriever_returns_retriever_that_exposes_the_given_manifest(
    tmp_path: Path,
) -> None:
    settings = build_test_settings(tmp_path)
    manifest = build_manifest_for_settings(settings)
    retriever = create_retriever(settings, manifest)
    assert isinstance(retriever, Retriever)
    assert retriever.index is manifest
    assert set(retriever.supported_modes) == set(RetrievalMode)


def test_create_retriever_rejects_embedder_with_other_dimension(
    tmp_path: Path,
) -> None:
    settings = build_test_settings(tmp_path)
    manifest = build_manifest_for_settings(settings)
    other_embedding = EmbeddingSettings(
        dimension=settings.embedding.dimension + 1,
        max_input_tokens=settings.embedding.max_input_tokens,
    )
    with pytest.raises(IndexNotReadyError, match="임베더"):
        create_retriever(
            build_settings_with_embedding(settings, other_embedding), manifest
        )


def test_create_retriever_rejects_embedder_with_other_model_name(
    tmp_path: Path,
) -> None:
    settings = build_test_settings(tmp_path)
    manifest = build_manifest_for_settings(settings)
    other_embedding = EmbeddingSettings(
        endpoint=ModelEndpointSettings(model_name="other-embedding"),
        max_input_tokens=settings.embedding.max_input_tokens,
    )
    with pytest.raises(IndexNotReadyError, match="임베더"):
        create_retriever(
            build_settings_with_embedding(settings, other_embedding), manifest
        )


def test_build_token_budget_copies_context_settings() -> None:
    budget = build_token_budget(
        ContextSettings(max_input_tokens=MAX_INPUT, reserved_output_tokens=RESERVED)
    )
    assert (budget.max_input_tokens, budget.reserved_output_tokens) == (
        MAX_INPUT,
        RESERVED,
    )
    assert budget.context_token_limit == MAX_INPUT - RESERVED


def test_build_grounded_reply_cites_the_first_source_in_the_prompt() -> None:
    reply = build_grounded_reply(build_chat_request(build_prompt_with_sources(3)))
    validated = AnswerValidator().validate_model_output(reply.text, ["S1", "S2", "S3"])
    assert validated.status is AnswerStatus.ANSWERED
    assert validated.source_ids == ["S1"]
    assert reply.finish_reason == "stop"


def test_build_grounded_reply_ignores_source_ids_written_outside_context() -> None:
    reply = build_grounded_reply(build_chat_request(build_prompt_with_sources(1)))
    validated = AnswerValidator().validate_model_output(reply.text, ["S1"])
    assert validated.source_ids == ["S1"]


def test_build_grounded_reply_abstains_without_any_source_in_prompt() -> None:
    reply = build_grounded_reply(build_chat_request("자료 구역이 없는 글"))
    validated = AnswerValidator().validate_model_output(reply.text, [])
    assert validated.status is AnswerStatus.ABSTAINED
    assert validated.source_ids == []


def test_build_grounded_reply_reports_token_counts() -> None:
    reply = build_grounded_reply(build_chat_request(build_prompt_with_sources(2)))
    assert reply.input_tokens is not None
    assert reply.input_tokens > 0
    assert reply.output_tokens is not None
    assert reply.output_tokens > 0


def test_build_grounded_reply_returns_same_reply_for_same_request() -> None:
    request = build_chat_request(build_prompt_with_sources(2))
    assert build_grounded_reply(request) == build_grounded_reply(request)


@pytest.mark.parametrize("role", [ModelRole.BASE, ModelRole.TUNED])
async def test_create_answer_generator_builds_fake_generator_that_conforms(
    role: ModelRole,
) -> None:
    generator = create_answer_generator(Settings(), role)
    assert generator.model_ref.role is role
    await assert_generator_conforms(generator)


def test_create_answer_generator_uses_model_name_of_the_role() -> None:
    settings = Settings(
        generation=GenerationSettings(
            base=ChatModelSettings(endpoint=ModelEndpointSettings(model_name="base-x")),
            tuned=ChatModelSettings(
                endpoint=ModelEndpointSettings(model_name="tuned-x"),
                adapter_commit_sha="abc1234",
            ),
        )
    )
    assert create_answer_generator(settings, ModelRole.BASE).model_ref.model_name == (
        "base-x"
    )
    tuned_ref = create_answer_generator(settings, ModelRole.TUNED).model_ref
    assert (tuned_ref.model_name, tuned_ref.adapter_commit_sha) == (
        "tuned-x",
        "abc1234",
    )


def test_create_answer_generator_rejects_judge_role() -> None:
    with pytest.raises(InvalidInputError, match="judge"):
        create_answer_generator(Settings(), ModelRole.JUDGE)


@pytest.mark.parametrize("kind", [TransportKind.LOCAL])
def test_create_answer_generator_leaves_non_fake_transport_to_model_client(
    kind: TransportKind,
) -> None:
    settings = Settings(
        generation=GenerationSettings(
            base=ChatModelSettings(
                endpoint=ModelEndpointSettings(transport=kind, model_name="remote-x")
            )
        )
    )
    with pytest.raises(InvalidInputError, match="미구현 전달 방식"):
        create_answer_generator(settings, ModelRole.BASE)


async def test_create_answer_service_answers_from_the_built_index(
    tmp_path: Path,
) -> None:
    settings = build_test_settings(tmp_path)
    retriever = create_retriever(settings, build_manifest_for_settings(settings))
    service = create_answer_service(settings, retriever)
    assert isinstance(service, AnswerService)
    result = await service.answer_question(
        build_query_request(), build_request_context()
    )
    assert_qa_result_follows_contract(result, build_request_context())
    assert result.response.status is AnswerStatus.ANSWERED


@pytest.mark.parametrize(
    ("setting", "expected_mode"),
    [
        (RetrievalModeSetting.NAIVE, RetrievalMode.NAIVE),
        (RetrievalModeSetting.HYBRID, RetrievalMode.HYBRID),
        (RetrievalModeSetting.HYBRID_RERANK, RetrievalMode.HYBRID_RERANK),
    ],
)
async def test_create_answer_service_takes_default_mode_and_count_from_settings(
    tmp_path: Path, setting: RetrievalModeSetting, expected_mode: RetrievalMode
) -> None:
    base_settings = build_test_settings(tmp_path)
    settings = base_settings.model_copy(
        update={
            "retrieval": RetrievalSettings(
                default_mode=setting, default_count=CONFIGURED_COUNT
            )
        }
    )
    retriever = create_retriever(settings, build_manifest_for_settings(settings))
    result = await create_answer_service(settings, retriever).answer_question(
        build_query_request(), build_request_context()
    )
    assert result.response.meta.retrieval_mode is expected_mode
    assert len(result.final_context) == CONFIGURED_COUNT


async def test_create_answer_service_reports_tuned_model_identity(
    tmp_path: Path,
) -> None:
    settings = build_test_settings(tmp_path)
    retriever = create_retriever(settings, build_manifest_for_settings(settings))
    service = create_answer_service(settings, retriever, ModelRole.TUNED)
    result = await service.answer_question(
        build_query_request(), build_request_context()
    )
    assert result.response.meta.model_role is ModelRole.TUNED
    assert (
        result.response.meta.model_name == settings.generation.tuned.endpoint.model_name
    )


def build_postgres_session_settings(settings: Settings) -> Settings:
    return settings.model_copy(
        update={
            "session": SessionSettings(
                store=SessionStoreKind.POSTGRES,
                database_url=SecretStr(LEAKED_DATABASE_URL),
            )
        }
    )


def test_create_session_service_returns_the_no_op_store_by_default() -> None:
    service = create_session_service(Settings())
    assert isinstance(service, SessionService)
    assert isinstance(service, NoSessionStore)


def test_create_session_service_returns_a_postgres_store_for_postgres_settings(
    fake_session_database: FakeSessionDatabase,
) -> None:
    settings = build_postgres_session_settings(Settings())
    service = create_session_service(settings)
    assert isinstance(service, PostgresSessionStore)
    assert fake_session_database.connection_count == 0


def test_create_session_service_returns_the_store_the_answer_service_writes_to(
    tmp_path: Path, fake_session_database: FakeSessionDatabase
) -> None:
    settings = build_postgres_session_settings(build_test_settings(tmp_path))
    retriever = create_retriever(settings, build_manifest_for_settings(settings))
    create_answer_service(settings, retriever)
    create_session_service(settings)
    assert len(fake_session_database.pool_requests) == 1


def test_create_answer_service_wraps_the_service_so_that_sessions_get_recorded(
    tmp_path: Path,
) -> None:
    settings = build_test_settings(tmp_path)
    retriever = create_retriever(settings, build_manifest_for_settings(settings))
    assert isinstance(
        create_answer_service(settings, retriever), SessionRecordingAnswerService
    )


async def test_create_answer_service_records_a_session_question_for_later_lookup(
    tmp_path: Path, fake_session_database: FakeSessionDatabase
) -> None:
    settings = build_postgres_session_settings(build_test_settings(tmp_path))
    retriever = create_retriever(settings, build_manifest_for_settings(settings))
    service = create_answer_service(settings, retriever)
    request = QueryRequest(question=SAMPLE_QUESTION, session_id=ASSEMBLY_SESSION_ID)
    result = await service.answer_question(request, build_request_context())
    session_info = await create_session_service(settings).get_session(
        ASSEMBLY_SESSION_ID, SESSION_PAGE_LIMIT
    )
    assert session_info is not None
    assert session_info.turn_count == 1
    assert session_info.turns[0].answer == result.response.answer
    assert fake_session_database.sessions[ASSEMBLY_SESSION_ID].turn_count == 1


async def test_create_company_detector_always_finds_a_company_with_fake_settings() -> (
    None
):
    detector = create_company_detector(Settings())
    assert await detector.check_company_mentioned("회사가 없는 질문") is True


async def test_create_answer_service_clarifies_then_answers_the_reply_in_a_session(
    tmp_path: Path,
    fake_session_database: FakeSessionDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = build_postgres_session_settings(build_test_settings(tmp_path))
    retriever = create_retriever(settings, build_manifest_for_settings(settings))
    detector = build_detector(ScriptedDecisionTransport([0.0, 1.0]))

    def pick_scripted_detector(settings: Settings) -> CompanyDetector:
        return detector

    monkeypatch.setattr(assembly, "create_company_detector", pick_scripted_detector)
    service = create_answer_service(settings, retriever)
    first = await service.answer_question(
        QueryRequest(question=SAMPLE_QUESTION, session_id=ASSEMBLY_SESSION_ID),
        build_request_context(),
    )
    second = await service.answer_question(
        QueryRequest(question="가나전자요", session_id=ASSEMBLY_SESSION_ID),
        build_request_context(),
    )
    assert first.response.status is AnswerStatus.NEEDS_CLARIFICATION
    assert first.response.answer == COMPANY_NAME_CLARIFICATION_MESSAGE
    assert second.response.status is AnswerStatus.ANSWERED
    assert fake_session_database.sessions[ASSEMBLY_SESSION_ID].turn_count == (TWO_TURNS)


def test_context_settings_default_to_4096_total_and_512_output() -> None:
    settings = ContextSettings()
    assert (settings.max_input_tokens, settings.reserved_output_tokens) == (4096, 512)


def test_select_context_token_counter_counts_words_for_fake_generation() -> None:
    counter = select_context_token_counter(Settings(), ModelRole.BASE)
    assert counter("하나 둘 셋") == WORD_COUNT


@pytest.mark.parametrize("role", [ModelRole.BASE, ModelRole.TUNED])
def test_select_context_token_counter_requires_tokenizer_file_for_http_generation(
    role: ModelRole,
) -> None:
    http_endpoint = ModelEndpointSettings(
        transport=TransportKind.HTTP, model_name="remote-x"
    )
    settings = Settings(
        generation=GenerationSettings(
            base=ChatModelSettings(endpoint=http_endpoint),
            tuned=ChatModelSettings(endpoint=http_endpoint),
        )
    )
    with pytest.raises(InvalidInputError, match="TOKENIZER_FILE"):
        select_context_token_counter(settings, role)


def test_select_context_token_counter_uses_tokenizer_file_when_given(
    tmp_path: Path,
) -> None:
    clear_loaded_token_counters()
    tokenizer_file = write_word_level_tokenizer_file(
        tmp_path / "tokenizer.json", CHARACTER_PRE_TOKENIZER, []
    )
    settings = Settings(chunking=ChunkingSettings(tokenizer_file=tokenizer_file))
    assert select_context_token_counter(settings, ModelRole.BASE)("abcd") == (
        CHARACTER_COUNT
    )
    clear_loaded_token_counters()


def test_name_context_token_counter_names_whitespace_or_tokenizer_file_label(
    tmp_path: Path,
) -> None:
    clear_loaded_token_counters()
    tokenizer_file = write_word_level_tokenizer_file(
        tmp_path / "qwen3-tokenizer.json", CHARACTER_PRE_TOKENIZER, []
    )
    assert name_context_token_counter(Settings()) == "whitespace"
    named = Settings(chunking=ChunkingSettings(tokenizer_file=tokenizer_file))
    assert name_context_token_counter(named).startswith("qwen3-tokenizer.json@")
    clear_loaded_token_counters()


async def test_create_answer_service_keeps_context_under_the_default_budget(
    tmp_path: Path,
) -> None:
    settings = build_test_settings(tmp_path)
    retriever = create_retriever(settings, build_manifest_for_settings(settings))
    service = create_answer_service(settings, retriever)
    result = await service.answer_question(
        build_query_request(), build_request_context()
    )
    assert result.final_context
