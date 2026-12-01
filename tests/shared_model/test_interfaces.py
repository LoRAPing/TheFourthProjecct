from collections.abc import Sequence
from datetime import UTC, datetime

import pytest

from kant4.shared_model.interfaces import (
    AnswerService,
    Embedder,
    Generator,
    Indexer,
    Judge,
    ProgressCallback,
    Reranker,
    Retriever,
    SessionService,
    TraceRecorder,
)
from kant4.shared_model.types import (
    ErrorCode,
    GenConfig,
    IndexBuildRequest,
    IndexManifest,
    IndexProgress,
    ModelInput,
    ModelRef,
    ModelResponse,
    QAResult,
    QueryMeta,
    QueryRequest,
    RequestContext,
    RetrievalMode,
    RetrievalRequest,
    RetrievalResult,
    SessionInfo,
)
from tests.shared_model.factories import (
    build_gen_config,
    build_index_build_request,
    build_index_manifest,
    build_model_input,
    build_model_ref,
    build_model_response,
    build_qa_result,
    build_retrieval_request,
    build_retrieval_result,
)

EMBEDDING_DIMENSION = 4
MAXIMUM_INPUT_TOKENS = 128
SESSION_ID = "session-0001"
SESSION_TIME = datetime(2026, 12, 1, tzinfo=UTC)
SESSION_PAGE_LIMIT = 20


class FakeEmbedder:
    @property
    def embedder_id(self) -> str:
        return "fake-embedder"

    @property
    def dimension(self) -> int:
        return EMBEDDING_DIMENSION

    @property
    def max_input_tokens(self) -> int:
        return MAXIMUM_INPUT_TOKENS

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def embed_chunks(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.0] * EMBEDDING_DIMENSION for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.0] * EMBEDDING_DIMENSION


class FakeReranker:
    @property
    def reranker_id(self) -> str:
        return "fake-reranker"

    @property
    def max_input_tokens(self) -> int:
        return MAXIMUM_INPUT_TOKENS

    def score_chunks(self, query: str, texts: Sequence[str]) -> list[float]:
        return [1.0 for _ in texts]


class FakeGenerator:
    @property
    def model_ref(self) -> ModelRef:
        return build_model_ref()

    async def generate_response(
        self, model_input: ModelInput, gen_config: GenConfig
    ) -> ModelResponse:
        return build_model_response()


class FakeJudge:
    @property
    def model_ref(self) -> ModelRef:
        return build_model_ref()

    async def request_judgement(
        self, model_input: ModelInput, gen_config: GenConfig
    ) -> ModelResponse:
        return build_model_response()


class FakeIndexer:
    def build_index(
        self,
        request: IndexBuildRequest,
        report_progress: ProgressCallback | None = None,
    ) -> IndexManifest:
        if report_progress is not None:
            report_progress(IndexProgress(stage="embed", done=0, total=0))
        return build_index_manifest()

    def get_manifest(self, index_name: str) -> IndexManifest | None:
        return None


class FakeRetriever:
    @property
    def supported_modes(self) -> Sequence[RetrievalMode]:
        return list(RetrievalMode)

    @property
    def index(self) -> IndexManifest:
        return build_index_manifest()

    async def retrieve_chunks(
        self, request: RetrievalRequest, ctx: RequestContext
    ) -> RetrievalResult:
        return build_retrieval_result()


class FakeAnswerService:
    async def answer_question(
        self, request: QueryRequest, ctx: RequestContext
    ) -> QAResult:
        return build_qa_result()


class FakeSessionService:
    async def get_session(self, session_id: str, limit: int) -> SessionInfo | None:
        if session_id != SESSION_ID:
            return None
        return SessionInfo(
            session_id=session_id,
            created_at=SESSION_TIME,
            last_active_at=SESSION_TIME,
            turn_count=0,
        )


class FakeTraceRecorder:
    def open_request_trace(self, request_id: str, question: str) -> str | None:
        return None

    def record_retrieval(
        self,
        trace_id: str | None,
        request: RetrievalRequest,
        result: RetrievalResult,
    ) -> None:
        return None

    def record_model_input(self, trace_id: str | None, model_input: ModelInput) -> None:
        return None

    def record_model_response(
        self, trace_id: str | None, model_ref: ModelRef, response: ModelResponse
    ) -> None:
        return None

    def record_failure(self, trace_id: str | None, error_code: ErrorCode) -> None:
        return None

    def close_request_trace(self, trace_id: str | None, meta: QueryMeta) -> None:
        return None


class EmptyObject:
    pass


class OnlyEmbedQuery:
    def embed_query(self, text: str) -> list[float]:
        return []


PROTOCOL_CASES = [
    pytest.param(Embedder, FakeEmbedder, id="embedder"),
    pytest.param(Reranker, FakeReranker, id="reranker"),
    pytest.param(Generator, FakeGenerator, id="generator"),
    pytest.param(Judge, FakeJudge, id="judge"),
    pytest.param(Indexer, FakeIndexer, id="indexer"),
    pytest.param(Retriever, FakeRetriever, id="retriever"),
    pytest.param(AnswerService, FakeAnswerService, id="answer_service"),
    pytest.param(SessionService, FakeSessionService, id="session_service"),
    pytest.param(TraceRecorder, FakeTraceRecorder, id="trace_recorder"),
]


@pytest.mark.parametrize(("protocol", "fake_class"), PROTOCOL_CASES)
def test_minimal_fake_satisfies_runtime_checkable_protocol(
    protocol: type, fake_class: type
) -> None:
    assert isinstance(fake_class(), protocol)


@pytest.mark.parametrize(("protocol", "fake_class"), PROTOCOL_CASES)
def test_empty_object_does_not_satisfy_protocol(
    protocol: type, fake_class: type
) -> None:
    assert not isinstance(EmptyObject(), protocol)


def test_partial_fake_does_not_satisfy_embedder() -> None:
    assert not isinstance(OnlyEmbedQuery(), Embedder)


def test_indexer_reports_progress_through_callback() -> None:
    reported: list[IndexProgress] = []
    indexer: Indexer = FakeIndexer()
    indexer.build_index(build_index_build_request(), reported.append)
    assert [progress.stage for progress in reported] == ["embed"]


def test_embedder_returns_vectors_of_declared_dimension() -> None:
    embedder: Embedder = FakeEmbedder()
    vectors = embedder.embed_chunks(["첫째", "둘째"])
    assert {len(vector) for vector in vectors} == {embedder.dimension}


async def test_generator_returns_model_response() -> None:
    generator: Generator = FakeGenerator()
    response = await generator.generate_response(
        build_model_input(), build_gen_config()
    )
    assert response.status == "completed"


async def test_judge_returns_model_response() -> None:
    judge: Judge = FakeJudge()
    response = await judge.request_judgement(build_model_input(), build_gen_config())
    assert response.status == "completed"


async def test_retriever_returns_retrieval_result() -> None:
    retriever: Retriever = FakeRetriever()
    result = await retriever.retrieve_chunks(
        build_retrieval_request(), RequestContext(request_id="request-1")
    )
    assert result.chunks[0].rank == 1


async def test_answer_service_returns_qa_result() -> None:
    service: AnswerService = FakeAnswerService()
    result = await service.answer_question(
        QueryRequest(question="질문"), RequestContext(request_id="request-1")
    )
    assert result.response.request_id == "request-1"


async def test_session_service_returns_session_info_for_a_known_session() -> None:
    service: SessionService = FakeSessionService()
    session_info = await service.get_session(SESSION_ID, SESSION_PAGE_LIMIT)
    assert session_info is not None
    assert session_info.session_id == SESSION_ID


async def test_session_service_returns_none_for_a_session_never_written() -> None:
    service: SessionService = FakeSessionService()
    assert await service.get_session("session-0002", SESSION_PAGE_LIMIT) is None


def test_trace_recorder_accepts_missing_trace_id() -> None:
    recorder: TraceRecorder = FakeTraceRecorder()
    recorder.record_failure(None, ErrorCode.INTERNAL)
    assert recorder.open_request_trace("request-1", "질문") is None
