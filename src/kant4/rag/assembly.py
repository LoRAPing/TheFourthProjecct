import json
import logging
from collections.abc import Callable

from pydantic import JsonValue

from kant4.model_client.factory import (
    build_model_ref,
    create_embedder,
    create_generator,
    create_reranker,
    create_yes_no_decider,
    select_generation_settings,
)
from kant4.model_client.generation import TransportBackedGenerator
from kant4.model_client.token_counting import (
    load_token_counter,
    load_tokenizer_file_label,
)
from kant4.model_client.transports import (
    ChatReply,
    ChatRequest,
    FakeChatTransport,
    count_whitespace_tokens,
)
from kant4.observability import create_trace_recorder
from kant4.rag.answering import (
    AnswerDefaults,
    CachingAnswerService,
    ClarificationMetaBasis,
    ClarificationSessionAccess,
    CompanyClarifyingAnswerService,
    CompanyDetector,
    RagAnswerService,
    SessionRecordingAnswerService,
)
from kant4.rag.cache import AnswerCacheScope, close_answer_caches, create_answer_cache
from kant4.rag.context import ContextAssembler, TokenBudget
from kant4.rag.indexing import (
    DocumentChunker,
    EmbeddingTokenLimit,
    IndexStore,
    JsonFileIndexStore,
    RagIndexer,
    close_qdrant_index_stores,
    create_qdrant_index_store,
)
from kant4.rag.prompting import (
    PROMPT_VERSION,
    build_rendered_prompt_token_counter,
    extract_source_ids,
)
from kant4.rag.retrieval import (
    Bm25Searcher,
    DenseSearcher,
    HybridSearcher,
    ModeRetriever,
    RerankStep,
)
from kant4.rag.session import close_session_stores, create_session_store
from kant4.shared_model.errors import (
    ContractError,
    IndexNotReadyError,
    InvalidInputError,
)
from kant4.shared_model.interfaces import (
    AnswerService,
    Embedder,
    Generator,
    Indexer,
    Retriever,
    SessionService,
)
from kant4.shared_model.types import (
    GenConfig,
    IndexManifest,
    ModelRef,
    ModelRole,
    RetrievalMode,
)
from kant4.util import (
    ChunkingSettings,
    ContextSettings,
    IndexSettings,
    IndexStoreKind,
    SessionStoreKind,
    Settings,
    TransportKind,
)

logger = logging.getLogger(__name__)

CLOSE_RESOURCE_STEPS: tuple[tuple[str, Callable[[], None]], ...] = (
    ("close_qdrant_index_stores", close_qdrant_index_stores),
    ("close_session_stores", close_session_stores),
    ("close_answer_caches", close_answer_caches),
)

EMBEDDER_FALLBACK_COUNTER_NAME = "embedder_fallback"
CHUNK_TARGET_TOKENS_PARAM = "chunk_target_tokens"
CHUNK_MAX_TOKENS_PARAM = "chunk_max_tokens"
COUNTER_NAME_PARAM = "token_counter"
WHITESPACE_COUNTER_NAME = "whitespace"
FAKE_ANSWER_TEXT = "[가짜 답변] 첫 번째 자료를 근거로 답합니다."
FAKE_ABSTAIN_TEXT = "[가짜 답변] 근거로 삼을 자료가 없습니다."


def create_qdrant_store_from_settings(settings: IndexSettings) -> IndexStore:
    if settings.qdrant_url is None:
        raise InvalidInputError(
            "INDEX_STORE=qdrant 인데 QDRANT_URL 이 없다. 환경변수 QDRANT_URL 을 채운다"
        )
    return create_qdrant_index_store(
        settings.qdrant_url, settings.qdrant_timeout_seconds
    )


def create_index_store(settings: Settings) -> IndexStore:
    if settings.index.store is IndexStoreKind.QDRANT:
        return create_qdrant_store_from_settings(settings.index)
    return JsonFileIndexStore(settings.index.directory)


def select_token_counter(
    chunking: ChunkingSettings, embedder: Embedder
) -> Callable[[str], int]:
    if chunking.tokenizer_file is None:
        return embedder.count_tokens
    return load_token_counter(chunking.tokenizer_file)


def select_rerank_token_counter(settings: Settings) -> Callable[[str], int]:
    if settings.chunking.tokenizer_file is not None:
        return load_token_counter(settings.chunking.tokenizer_file)
    if settings.embedding.tokenizer_file is not None:
        return load_token_counter(settings.embedding.tokenizer_file)
    return count_whitespace_tokens


def name_token_counter(chunking: ChunkingSettings) -> str:
    if chunking.tokenizer_file is None:
        return EMBEDDER_FALLBACK_COUNTER_NAME
    return load_tokenizer_file_label(chunking.tokenizer_file)


def pick_chunk_max_tokens(chunking: ChunkingSettings, embedder: Embedder) -> int:
    if chunking.tokenizer_file is None:
        return min(chunking.max_tokens, embedder.max_input_tokens)
    return chunking.max_tokens


def pick_chunk_target_tokens(chunking: ChunkingSettings, embedder: Embedder) -> int:
    return min(chunking.target_tokens, pick_chunk_max_tokens(chunking, embedder))


def build_embedding_token_limit(
    chunking: ChunkingSettings, embedder: Embedder
) -> EmbeddingTokenLimit | None:
    if chunking.tokenizer_file is None:
        return None
    return EmbeddingTokenLimit(embedder.count_tokens, embedder.max_input_tokens)


def create_document_chunker(settings: Settings, embedder: Embedder) -> DocumentChunker:
    chunking = settings.chunking
    return DocumentChunker(
        select_token_counter(chunking, embedder),
        pick_chunk_max_tokens(chunking, embedder),
        pick_chunk_target_tokens(chunking, embedder),
        build_embedding_token_limit(chunking, embedder),
    )


def build_chunking_params(
    chunking: ChunkingSettings, embedder: Embedder
) -> dict[str, JsonValue]:
    return {
        CHUNK_TARGET_TOKENS_PARAM: pick_chunk_target_tokens(chunking, embedder),
        CHUNK_MAX_TOKENS_PARAM: pick_chunk_max_tokens(chunking, embedder),
        COUNTER_NAME_PARAM: name_token_counter(chunking),
    }


def create_indexer(settings: Settings) -> Indexer:
    embedder = create_embedder(settings)
    return RagIndexer(
        embedder,
        create_index_store(settings),
        chunker=create_document_chunker(settings, embedder),
        index_params=build_chunking_params(settings.chunking, embedder),
    )


def create_retriever(settings: Settings, manifest: IndexManifest) -> Retriever:
    embedder = create_embedder(settings)
    if embedder.embedder_id != manifest.embedder_id:
        raise IndexNotReadyError(
            f"임베더({embedder.embedder_id})와 색인({manifest.embedder_id})이 다르다. "
            "색인을 다시 만들거나 임베딩 설정을 맞춘다"
        )
    store = create_index_store(settings)
    dense_searcher = DenseSearcher(embedder, store, manifest.index_name)
    bm25_searcher = Bm25Searcher(store, manifest.index_name)
    return ModeRetriever(
        manifest,
        dense_searcher,
        HybridSearcher(dense_searcher, bm25_searcher),
        RerankStep(create_reranker(settings), select_rerank_token_counter(settings)),
    )


def build_grounded_reply(request: ChatRequest) -> ChatReply:
    prompt_text = request.messages[-1].content if request.messages else ""
    source_ids = extract_source_ids(prompt_text)[:1]
    reply_text = json.dumps(
        {
            "status": "answered" if source_ids else "abstained",
            "answer": FAKE_ANSWER_TEXT if source_ids else FAKE_ABSTAIN_TEXT,
            "source_ids": source_ids,
        },
        ensure_ascii=False,
    )
    return ChatReply(
        text=reply_text,
        finish_reason="stop",
        input_tokens=sum(
            count_whitespace_tokens(message.content) for message in request.messages
        ),
        output_tokens=count_whitespace_tokens(reply_text),
    )


def create_answer_generator(settings: Settings, role: ModelRole) -> Generator:
    generation_settings = select_generation_settings(settings, role)
    if generation_settings.endpoint.transport is not TransportKind.FAKE:
        return create_generator(settings, role)
    return TransportBackedGenerator(
        FakeChatTransport(reply_rule=build_grounded_reply),
        build_model_ref(generation_settings, role),
        generation_settings.endpoint.timeout_seconds,
    )


def select_context_token_counter(
    settings: Settings, role: ModelRole
) -> Callable[[str], int]:
    tokenizer_file = settings.chunking.tokenizer_file
    if tokenizer_file is not None:
        return load_token_counter(tokenizer_file)
    generation_settings = select_generation_settings(settings, role)
    if generation_settings.endpoint.transport is TransportKind.FAKE:
        return count_whitespace_tokens
    raise InvalidInputError(
        "생성 모델이 fake 가 아닌데 TOKENIZER_FILE 이 없어 문맥 토큰을 셀 수 없다. "
        "환경변수 TOKENIZER_FILE 에 Qwen3 tokenizer.json 경로를 채운다"
    )


def name_context_token_counter(settings: Settings) -> str:
    tokenizer_file = settings.chunking.tokenizer_file
    if tokenizer_file is None:
        return WHITESPACE_COUNTER_NAME
    return load_tokenizer_file_label(tokenizer_file)


def build_token_budget(settings: ContextSettings) -> TokenBudget:
    return TokenBudget(
        max_input_tokens=settings.max_input_tokens,
        reserved_output_tokens=settings.reserved_output_tokens,
    )


def build_answer_cache_scope(
    settings: Settings,
    retriever: Retriever,
    defaults: AnswerDefaults,
    model_ref: ModelRef,
) -> AnswerCacheScope:
    manifest = retriever.index
    return AnswerCacheScope(
        index_name=manifest.index_name,
        embedder_id=manifest.embedder_id,
        index_fingerprint=manifest.fingerprint,
        reranker_transport=settings.rerank.endpoint.transport.value,
        reranker_id=create_reranker(settings).reranker_id,
        retrieval_count=defaults.retrieval_count,
        default_retrieval_mode=defaults.retrieval_mode,
        prompt_version=PROMPT_VERSION,
        model_ref=model_ref,
        gen_config=defaults.gen_config,
        context_max_input_tokens=settings.context.max_input_tokens,
        context_reserved_output_tokens=settings.context.reserved_output_tokens,
        context_counter_name=name_context_token_counter(settings),
    )


def create_company_detector(settings: Settings) -> CompanyDetector:
    return CompanyDetector(
        create_yes_no_decider(settings),
        settings.decision.company_detection_threshold,
    )


def create_answer_service(
    settings: Settings, retriever: Retriever, role: ModelRole = ModelRole.BASE
) -> AnswerService:
    budget = build_token_budget(settings.context)
    token_counter = select_context_token_counter(settings, role)
    defaults = AnswerDefaults(
        retrieval_mode=RetrievalMode(settings.retrieval.default_mode.value),
        retrieval_count=settings.retrieval.default_count,
        gen_config=GenConfig(
            do_sample=False, max_new_tokens=budget.reserved_output_tokens
        ),
    )
    generator = create_answer_generator(settings, role)
    trace_recorder = create_trace_recorder(settings)
    answer_service: AnswerService = RagAnswerService(
        retriever,
        generator,
        ContextAssembler(budget, build_rendered_prompt_token_counter(token_counter)),
        trace_recorder,
        defaults,
    )
    if settings.cache.answer_cache_enabled:
        answer_service = CachingAnswerService(
            answer_service,
            create_answer_cache(settings.cache),
            build_answer_cache_scope(
                settings, retriever, defaults, generator.model_ref
            ),
            trace_recorder,
        )
    session_store = create_session_store(settings)
    answer_service = CompanyClarifyingAnswerService(
        answer_service,
        create_company_detector(settings),
        ClarificationSessionAccess(
            session_store, settings.session.store is not SessionStoreKind.NONE
        ),
        trace_recorder,
        ClarificationMetaBasis(generator.model_ref, defaults.retrieval_mode),
    )
    return SessionRecordingAnswerService(answer_service, session_store)


def create_session_service(settings: Settings) -> SessionService:
    return create_session_store(settings)


def close_rag_resources() -> None:
    for action, close_resources in CLOSE_RESOURCE_STEPS:
        try:
            close_resources()
        except ContractError as error:
            logger.warning(
                "자원 정리 실패 action=%s error=%s", action, type(error).__name__
            )
