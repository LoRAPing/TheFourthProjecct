import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from kant4.model_client.embedding import TransportBackedEmbedder
from kant4.model_client.generation import TransportBackedGenerator
from kant4.model_client.rerank import TransportBackedReranker
from kant4.model_client.transports import (
    ChatReply,
    ChatTransport,
    FakeChatTransport,
    count_whitespace_tokens,
)
from kant4.rag.answering import AnswerDefaults, RagAnswerService
from kant4.rag.assembly import create_indexer
from kant4.rag.context import ContextAssembler, TokenBudget
from kant4.rag.indexing import IndexStore, InMemoryIndexStore, RagIndexer
from kant4.rag.prompting.instructions import CONTEXT_TAG
from kant4.rag.retrieval import (
    Bm25Searcher,
    DenseSearcher,
    HybridSearcher,
    ModeRetriever,
    RerankStep,
)
from kant4.shared_model.types import (
    ChatMessage,
    Chunk,
    ErrorCode,
    GenConfig,
    IndexBuildRequest,
    IndexManifest,
    ModelInput,
    ModelRef,
    ModelResponse,
    QueryMeta,
    QueryRequest,
    RequestContext,
    RetrievalMode,
    RetrievalRequest,
    RetrievalResult,
    RetrievedChunk,
)
from kant4.util import (
    ChunkingSettings,
    ContextSettings,
    EmbeddingSettings,
    IndexSettings,
    RetrievalSettings,
    Settings,
)
from tests.model_client.builders import (
    TEST_ROOMY_RERANK_INPUT_TOKENS,
    TEST_TIMEOUT_SECONDS,
    build_chat_model_ref,
    build_embedder,
    build_reranker,
)
from tests.shared_model.factories import build_index_manifest

FIXTURE_DOCUMENTS_DIR = (
    Path(__file__).resolve().parent.parent / "fixtures" / "documents"
)
FIXTURE_DOCUMENT_COUNT = 3
FIXTURE_INDEX_NAME = "fixture-index"
SMALL_CHUNK_TOKEN_LIMIT = 32
DEFAULT_TEST_RETRIEVAL_COUNT = 3
DEFAULT_TEST_MODE = RetrievalMode.HYBRID
DEFAULT_CONTEXT_TOKEN_LIMIT = 1000
GEN_MAX_NEW_TOKENS = 100
SAMPLE_QUESTION = "가나전자 주식 소각 예정일은 언제인가요?"
HARNESS_CONTEXT_SECTION_PATTERN = re.compile(
    rf"\[{CONTEXT_TAG}\]\n(.*)\n\[/{CONTEXT_TAG}\]", re.DOTALL
)
MANIFEST_CREATED_AT = datetime(2026, 12, 1, tzinfo=UTC)
STORE_VECTORS = [[1.0, 0.0], [0.0, 1.0]]


def build_chunk(
    chunk_id: str = "doc-1#0",
    text: str = "본문",
    title: str | None = None,
    pages: tuple[int, ...] | None = None,
) -> Chunk:
    doc_id = chunk_id.split("#")[0]
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        source=f"{doc_id}.md",
        title=title,
        pages=pages,
        text=text,
    )


STORE_CHUNKS = [
    build_chunk("doc-a#0", "주식 소각 결정"),
    build_chunk("doc-b#0", "사업 보고서 매출"),
]


def build_retrieved_chunks(chunks: list[Chunk]) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(rank=rank, score=1.0 / rank, chunk=chunk)
        for rank, chunk in enumerate(chunks, start=1)
    ]


def build_request_context(trace_id: str | None = None) -> RequestContext:
    return RequestContext(request_id="request-1", trace_id=trace_id)


def build_query_request(
    question: str = SAMPLE_QUESTION, mode: RetrievalMode | None = None
) -> QueryRequest:
    return QueryRequest(question=question, retrieval_mode=mode)


def build_manifest_for(
    embedder: TransportBackedEmbedder, chunk_count: int = 1
) -> IndexManifest:
    return IndexManifest(
        index_name=FIXTURE_INDEX_NAME,
        embedder_id=embedder.embedder_id,
        embedding_dim=embedder.dimension,
        document_count=1,
        chunk_count=chunk_count,
        fingerprint="fingerprint-1",
        max_chunk_tokens=embedder.max_input_tokens,
        created_at=MANIFEST_CREATED_AT,
    )


def build_test_settings(
    tmp_path: Path,
    chunk_token_limit: int = SMALL_CHUNK_TOKEN_LIMIT,
    context_settings: ContextSettings | None = None,
) -> Settings:
    return Settings(
        embedding=EmbeddingSettings(max_input_tokens=chunk_token_limit),
        chunking=ChunkingSettings(
            target_tokens=chunk_token_limit, max_tokens=chunk_token_limit
        ),
        retrieval=RetrievalSettings(default_count=DEFAULT_TEST_RETRIEVAL_COUNT),
        context=ContextSettings() if context_settings is None else context_settings,
        index=IndexSettings(
            directory=tmp_path / "index",
            name=FIXTURE_INDEX_NAME,
            documents_directory=FIXTURE_DOCUMENTS_DIR,
        ),
    )


def build_manifest_for_settings(settings: Settings) -> IndexManifest:
    return create_indexer(settings).build_index(
        IndexBuildRequest(
            documents_dir=settings.index.documents_directory,
            index_name=settings.index.name,
        )
    )


@dataclass(frozen=True)
class IndexedFixture:
    store: InMemoryIndexStore
    embedder: TransportBackedEmbedder
    reranker: TransportBackedReranker
    manifest: IndexManifest


def build_indexed_fixture(
    documents_dir: Path = FIXTURE_DOCUMENTS_DIR,
) -> IndexedFixture:
    embedder = build_embedder()
    store = InMemoryIndexStore()
    manifest = RagIndexer(embedder, store).build_index(
        IndexBuildRequest(documents_dir=documents_dir, index_name=FIXTURE_INDEX_NAME)
    )
    return IndexedFixture(
        store,
        embedder,
        build_reranker(max_input_tokens=TEST_ROOMY_RERANK_INPUT_TOKENS),
        manifest,
    )


def build_mode_retriever(indexed: IndexedFixture) -> ModeRetriever:
    dense_searcher = DenseSearcher(indexed.embedder, indexed.store, FIXTURE_INDEX_NAME)
    bm25_searcher = Bm25Searcher(indexed.store, FIXTURE_INDEX_NAME)
    return ModeRetriever(
        indexed.manifest,
        dense_searcher,
        HybridSearcher(dense_searcher, bm25_searcher),
        RerankStep(indexed.reranker, count_whitespace_tokens),
    )


class StubRetriever:
    def __init__(
        self, chunks: list[Chunk] | None = None, failure: Exception | None = None
    ) -> None:
        self._chunks = [] if chunks is None else chunks
        self._failure = failure
        self.received_requests: list[RetrievalRequest] = []

    @property
    def supported_modes(self) -> list[RetrievalMode]:
        return list(RetrievalMode)

    @property
    def index(self) -> IndexManifest:
        return build_manifest_for(build_embedder())

    async def retrieve_chunks(
        self, request: RetrievalRequest, ctx: RequestContext
    ) -> RetrievalResult:
        self.received_requests.append(request)
        if self._failure is not None:
            raise self._failure
        return RetrievalResult(
            mode=request.mode,
            k=request.k,
            chunks=build_retrieved_chunks(self._chunks)[: request.k],
        )


class RecordingTraceRecorder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []
        self.failures: list[ErrorCode] = []
        self.closed_metas: list[QueryMeta] = []
        self.model_inputs: list[ModelInput] = []

    def open_request_trace(self, request_id: str, question: str) -> str | None:
        self.calls.append(("open", None))
        return "trace-1"

    def record_retrieval(
        self,
        trace_id: str | None,
        request: RetrievalRequest,
        result: RetrievalResult,
    ) -> None:
        self.calls.append(("retrieval", trace_id))

    def record_model_input(self, trace_id: str | None, model_input: ModelInput) -> None:
        self.calls.append(("model_input", trace_id))
        self.model_inputs.append(model_input)

    def record_model_response(
        self, trace_id: str | None, model_ref: ModelRef, response: ModelResponse
    ) -> None:
        self.calls.append(("model_response", trace_id))

    def record_failure(self, trace_id: str | None, error_code: ErrorCode) -> None:
        self.calls.append(("failure", trace_id))
        self.failures.append(error_code)

    def close_request_trace(self, trace_id: str | None, meta: QueryMeta) -> None:
        self.calls.append(("close", trace_id))
        self.closed_metas.append(meta)


class FixedQueryEmbedder:
    def __init__(self, query_vector: list[float]) -> None:
        self._query_vector = query_vector

    @property
    def embedder_id(self) -> str:
        return "fixed-query-embedder"

    @property
    def dimension(self) -> int:
        return len(self._query_vector)

    @property
    def max_input_tokens(self) -> int:
        return SMALL_CHUNK_TOKEN_LIMIT

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def embed_chunks(self, texts: Sequence[str]) -> list[list[float]]:
        return [list(self._query_vector) for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return list(self._query_vector)


class ScriptedReranker:
    def __init__(self, scores: list[float]) -> None:
        self._scores = scores
        self.call_count = 0

    @property
    def reranker_id(self) -> str:
        return "scripted-reranker"

    @property
    def max_input_tokens(self) -> int:
        return SMALL_CHUNK_TOKEN_LIMIT

    def score_chunks(self, query: str, texts: Sequence[str]) -> list[float]:
        self.call_count += 1
        return list(self._scores)


def build_json_reply(
    status: str = "answered",
    answer: str = "소각 예정일은 2025-07-31 입니다.",
    source_ids: tuple[str, ...] = ("S1",),
    input_tokens: int | None = 120,
    output_tokens: int | None = 30,
) -> ChatReply:
    text = json.dumps(
        {
            "status": status,
            "answer": answer,
            "source_ids": list(source_ids),
        },
        ensure_ascii=False,
    )
    return ChatReply(
        text=text,
        finish_reason="stop",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


def build_answer_chunks() -> list[Chunk]:
    return [
        build_chunk("doc-1#0", "소각 예정일은 2025-07-31 이다", title="3. 소각 예정일"),
        build_chunk("doc-2#0", "이사회 결의일은 2025-07-24 이다", pages=(2, 3)),
        build_chunk("doc-3#0", "소각 예정금액은 3,600,000,000 원이다"),
    ]


@dataclass(frozen=True)
class ServiceHarness:
    service: RagAnswerService
    transport: ChatTransport
    recorder: RecordingTraceRecorder
    retriever: StubRetriever


def count_chunk_body_words(messages: Sequence[ChatMessage]) -> int:
    context_section = HARNESS_CONTEXT_SECTION_PATTERN.search(messages[-1].content)
    if context_section is None or not context_section.group(1):
        return 0
    context_blocks = context_section.group(1).split("\n\n")
    return sum(
        count_whitespace_tokens(block.split("\n", 1)[1]) for block in context_blocks
    )


def build_service_harness(
    chunks: list[Chunk] | None = None,
    transport: ChatTransport | None = None,
    retriever_failure: Exception | None = None,
    context_token_limit: int = DEFAULT_CONTEXT_TOKEN_LIMIT,
    model_ref: ModelRef | None = None,
) -> ServiceHarness:
    retriever = StubRetriever(
        build_answer_chunks() if chunks is None else chunks, retriever_failure
    )
    chat_transport = (
        FakeChatTransport(replies=[build_json_reply()])
        if transport is None
        else transport
    )
    recorder = RecordingTraceRecorder()
    service = RagAnswerService(
        retriever,
        TransportBackedGenerator(
            chat_transport,
            build_chat_model_ref() if model_ref is None else model_ref,
            TEST_TIMEOUT_SECONDS,
        ),
        ContextAssembler(
            TokenBudget(context_token_limit + 1, reserved_output_tokens=1),
            count_chunk_body_words,
        ),
        recorder,
        AnswerDefaults(
            retrieval_mode=DEFAULT_TEST_MODE,
            retrieval_count=DEFAULT_TEST_RETRIEVAL_COUNT,
            gen_config=GenConfig(do_sample=False, max_new_tokens=GEN_MAX_NEW_TOKENS),
        ),
    )
    return ServiceHarness(service, chat_transport, recorder, retriever)


def build_named_index_manifest(index_name: str = FIXTURE_INDEX_NAME) -> IndexManifest:
    return build_index_manifest().model_copy(update={"index_name": index_name})


def write_index_with_default_manifest(
    store: IndexStore,
    index_name: str,
    chunks: Sequence[Chunk],
    vectors: Sequence[Sequence[float]],
) -> None:
    store.write_index(
        index_name, chunks, vectors, build_named_index_manifest(index_name)
    )
