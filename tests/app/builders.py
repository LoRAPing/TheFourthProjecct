from collections.abc import Mapping
from pathlib import Path

import pytest

from kant4.app.api.readiness import ServiceReadiness
from kant4.app.cli import run_build_index_command
from kant4.app.service_loader import AnsweringServices
from kant4.model_client.generation import TransportBackedGenerator
from kant4.model_client.transports import ChatTransport, count_whitespace_tokens
from kant4.observability import NoopTraceRecorder
from kant4.rag import assembly
from kant4.rag.prompting import build_answer_messages, render_chat_template
from kant4.shared_model.interfaces import AnswerService, Generator
from kant4.shared_model.types import (
    AnswerStatus,
    Citation,
    ErrorCode,
    ModelRef,
    ModelRole,
    QAResult,
    QueryMeta,
    QueryRequest,
    QueryResponse,
    RequestContext,
    RetrievalMode,
)
from kant4.util import Settings, load_settings
from tests.model_client.builders import build_embedder
from tests.rag.builders import (
    FIXTURE_DOCUMENTS_DIR,
    FIXTURE_INDEX_NAME,
    SAMPLE_QUESTION,
    SMALL_CHUNK_TOKEN_LIMIT,
    StubRetriever,
    build_manifest_for,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
ENVIRONMENT_EXAMPLE_PATH = REPOSITORY_ROOT / ".env.example"
STUB_REQUEST_ID = "stub-request-id"
OVER_LIMIT_QUESTION = "소각 " * 40
UNIQUE_QUESTION_WORD = "고유질문단어"
UNIQUE_QUESTION = f"가나전자 {UNIQUE_QUESTION_WORD} 소각 예정일은 언제인가요?"
ONE_TOKEN = 1
QUESTION_ONLY_PROMPT_TOKENS = count_whitespace_tokens(
    render_chat_template(build_answer_messages(SAMPLE_QUESTION, []))
)
NO_CONTEXT_ENVIRONMENT = {
    "CONTEXT_MAX_INPUT_TOKENS": str(QUESTION_ONLY_PROMPT_TOKENS + ONE_TOKEN * 2),
    "CONTEXT_RESERVED_OUTPUT_TOKENS": str(ONE_TOKEN),
}


def list_environment_variable_names() -> list[str]:
    lines = ENVIRONMENT_EXAMPLE_PATH.read_text(encoding="utf-8").splitlines()
    return [line.split("=")[0] for line in lines if "=" in line]


def build_app_environment(tmp_path: Path) -> dict[str, str]:
    return {
        "INDEX_DIR": str(tmp_path / "index"),
        "INDEX_NAME": FIXTURE_INDEX_NAME,
        "DOCUMENTS_DIR": str(FIXTURE_DOCUMENTS_DIR),
        "EMBEDDING_MAX_INPUT_TOKENS": str(SMALL_CHUNK_TOKEN_LIMIT),
        "CHUNK_TARGET_TOKENS": str(SMALL_CHUNK_TOKEN_LIMIT),
        "CHUNK_MAX_TOKENS": str(SMALL_CHUNK_TOKEN_LIMIT),
    }


def apply_environment(
    monkeypatch: pytest.MonkeyPatch, environment: Mapping[str, str]
) -> None:
    for name in list_environment_variable_names():
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)


def prepare_indexed_settings(
    monkeypatch: pytest.MonkeyPatch, environment: Mapping[str, str]
) -> Settings:
    apply_environment(monkeypatch, environment)
    assert run_build_index_command([]) == 0
    return load_settings(environment)


def install_chat_transport(
    monkeypatch: pytest.MonkeyPatch, transport: ChatTransport
) -> None:
    def create_generator_on_transport(settings: Settings, role: ModelRole) -> Generator:
        return TransportBackedGenerator(
            transport, ModelRef(role=role, model_name="app-test-model"), 5.0
        )

    monkeypatch.setattr(
        assembly, "create_answer_generator", create_generator_on_transport
    )


def build_stub_response(
    status: AnswerStatus, error_code: ErrorCode | None = None
) -> QueryResponse:
    citations = (
        [Citation(source_id="S1", book_id="doc-1", file_name="doc-1.md")]
        if status is AnswerStatus.ANSWERED
        else []
    )
    return QueryResponse(
        request_id=STUB_REQUEST_ID,
        status=status,
        answer="스텁 답변",
        citations=citations,
        error_code=error_code,
        meta=QueryMeta(retrieval_mode=RetrievalMode.HYBRID),
    )


class StubAnswerService:
    def __init__(self, response: QueryResponse) -> None:
        self._response = response
        self.received_requests: list[QueryRequest] = []
        self.received_contexts: list[RequestContext] = []

    async def answer_question(
        self, request: QueryRequest, ctx: RequestContext
    ) -> QAResult:
        self.received_requests.append(request)
        self.received_contexts.append(ctx)
        return QAResult(response=self._response)


def build_ready_readiness(answer_service: AnswerService) -> ServiceReadiness:
    manifest = build_manifest_for(build_embedder())
    return ServiceReadiness(
        index_name=manifest.index_name,
        default_retrieval_mode=RetrievalMode.HYBRID,
        services=AnsweringServices(
            manifest=manifest,
            retriever=StubRetriever(),
            answer_service=answer_service,
        ),
    )


class StaticTraceRecorder(NoopTraceRecorder):
    def __init__(self, trace_id: str | None) -> None:
        self._trace_id = trace_id
        self.opened: list[tuple[str, str]] = []

    def open_request_trace(self, request_id: str, question: str) -> str | None:
        self.opened.append((request_id, question))
        return self._trace_id
