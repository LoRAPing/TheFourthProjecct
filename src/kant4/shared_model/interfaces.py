from collections.abc import Callable, Sequence
from typing import Protocol, runtime_checkable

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
    YesNoEstimate,
    YesNoQuestion,
)

ProgressCallback = Callable[[IndexProgress], None]


@runtime_checkable
class Embedder(Protocol):
    @property
    def embedder_id(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    @property
    def max_input_tokens(self) -> int: ...

    def count_tokens(self, text: str) -> int: ...

    def embed_chunks(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


@runtime_checkable
class Reranker(Protocol):
    @property
    def reranker_id(self) -> str: ...

    @property
    def max_input_tokens(self) -> int: ...

    def score_chunks(self, query: str, texts: Sequence[str]) -> list[float]: ...


@runtime_checkable
class Generator(Protocol):
    @property
    def model_ref(self) -> ModelRef: ...

    async def generate_response(
        self, model_input: ModelInput, gen_config: GenConfig
    ) -> ModelResponse: ...


@runtime_checkable
class Judge(Protocol):
    @property
    def model_ref(self) -> ModelRef: ...

    async def request_judgement(
        self, model_input: ModelInput, gen_config: GenConfig
    ) -> ModelResponse: ...


@runtime_checkable
class YesNoDecider(Protocol):
    async def estimate_yes_probability(
        self, state_text: str, question: YesNoQuestion
    ) -> YesNoEstimate: ...


@runtime_checkable
class Indexer(Protocol):
    def build_index(
        self,
        request: IndexBuildRequest,
        report_progress: ProgressCallback | None = None,
    ) -> IndexManifest: ...

    def get_manifest(self, index_name: str) -> IndexManifest | None: ...


@runtime_checkable
class Retriever(Protocol):
    @property
    def supported_modes(self) -> Sequence[RetrievalMode]: ...

    @property
    def index(self) -> IndexManifest: ...

    async def retrieve_chunks(
        self, request: RetrievalRequest, ctx: RequestContext
    ) -> RetrievalResult: ...


@runtime_checkable
class AnswerService(Protocol):
    async def answer_question(
        self, request: QueryRequest, ctx: RequestContext
    ) -> QAResult: ...


@runtime_checkable
class SessionService(Protocol):
    async def get_session(self, session_id: str, limit: int) -> SessionInfo | None: ...


@runtime_checkable
class TraceRecorder(Protocol):
    def open_request_trace(self, request_id: str, question: str) -> str | None: ...

    def record_retrieval(
        self,
        trace_id: str | None,
        request: RetrievalRequest,
        result: RetrievalResult,
    ) -> None: ...

    def record_model_input(
        self, trace_id: str | None, model_input: ModelInput
    ) -> None: ...

    def record_model_response(
        self, trace_id: str | None, model_ref: ModelRef, response: ModelResponse
    ) -> None: ...

    def record_failure(self, trace_id: str | None, error_code: ErrorCode) -> None: ...

    def close_request_trace(self, trace_id: str | None, meta: QueryMeta) -> None: ...
