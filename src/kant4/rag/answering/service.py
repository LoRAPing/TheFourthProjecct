import logging
import time
from dataclasses import dataclass, field

from kant4.rag.answering.citations import CitationMapper
from kant4.rag.answering.follow_up import (
    FollowUpQueryRequest,
    build_follow_up_search_text,
)
from kant4.rag.answering.messages import (
    NO_EVIDENCE_ANSWER,
    find_error_answer,
)
from kant4.rag.answering.trace_closing import close_request_trace_without_raising
from kant4.rag.answering.validator import AnswerValidator
from kant4.rag.context import (
    AnswerMessagesBuilder,
    AssembledContext,
    ContextAssembler,
)
from kant4.rag.prompting import (
    PROMPT_VERSION,
    AnswerPromptTemplate,
    build_answer_messages,
)
from kant4.shared_model.errors import ContractError
from kant4.shared_model.interfaces import Generator, Retriever, TraceRecorder
from kant4.shared_model.types import (
    AnswerStatus,
    Citation,
    ContextItem,
    ErrorCode,
    GenConfig,
    QAResult,
    QueryMeta,
    QueryRequest,
    QueryResponse,
    RequestContext,
    RetrievalMode,
    RetrievalRequest,
    TokenUsage,
)

MILLISECONDS_PER_SECOND = 1000.0

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AnswerDefaults:
    retrieval_mode: RetrievalMode
    retrieval_count: int
    gen_config: GenConfig


@dataclass(frozen=True)
class AnswerOutcome:
    status: AnswerStatus
    answer: str
    citations: list[Citation] = field(default_factory=list[Citation])
    error_code: ErrorCode | None = None


@dataclass
class AnswerRun:
    final_context: list[ContextItem] = field(default_factory=list[ContextItem])
    token_usage: TokenUsage | None = None


class RagAnswerService:
    def __init__(
        self,
        retriever: Retriever,
        generator: Generator,
        context_assembler: ContextAssembler,
        trace_recorder: TraceRecorder,
        defaults: AnswerDefaults,
    ) -> None:
        self._retriever = retriever
        self._generator = generator
        self._context_assembler = context_assembler
        self._trace_recorder = trace_recorder
        self._defaults = defaults
        self._prompt_template = AnswerPromptTemplate()
        self._answer_validator = AnswerValidator()
        self._citation_mapper = CitationMapper()

    async def answer_question(
        self, request: QueryRequest, ctx: RequestContext
    ) -> QAResult:
        started_at = time.perf_counter()
        retrieval_mode = request.retrieval_mode or self._defaults.retrieval_mode
        run = AnswerRun()
        try:
            outcome = await self._resolve_outcome(request, ctx, retrieval_mode, run)
        except BaseException:
            self._close_trace(ctx, retrieval_mode, started_at, run)
            raise
        meta = self._close_trace(ctx, retrieval_mode, started_at, run)
        response = QueryResponse(
            request_id=ctx.request_id,
            status=outcome.status,
            answer=outcome.answer,
            citations=outcome.citations,
            error_code=outcome.error_code,
            meta=meta,
        )
        return QAResult(response=response, final_context=run.final_context)

    def _close_trace(
        self,
        ctx: RequestContext,
        retrieval_mode: RetrievalMode,
        started_at: float,
        run: AnswerRun,
    ) -> QueryMeta:
        meta = self._build_meta(ctx, retrieval_mode, started_at, run.token_usage)
        close_request_trace_without_raising(self._trace_recorder, ctx.trace_id, meta)
        return meta

    async def _resolve_outcome(
        self,
        request: QueryRequest,
        ctx: RequestContext,
        retrieval_mode: RetrievalMode,
        run: AnswerRun,
    ) -> AnswerOutcome:
        try:
            return await self._execute_pipeline(request, ctx, retrieval_mode, run)
        except ContractError as error:
            logger.warning(
                "질문 처리 실패 request_id=%s error_code=%s",
                ctx.request_id,
                error.code.value,
            )
            return self._build_error_outcome(ctx, error.code)
        except Exception:
            logger.exception("예상하지 못한 오류 request_id=%s", ctx.request_id)
            return self._build_error_outcome(ctx, ErrorCode.INTERNAL)

    async def _execute_pipeline(
        self,
        request: QueryRequest,
        ctx: RequestContext,
        retrieval_mode: RetrievalMode,
        run: AnswerRun,
    ) -> AnswerOutcome:
        retrieval_request = RetrievalRequest(
            query=build_search_text(request),
            mode=retrieval_mode,
            k=self._defaults.retrieval_count,
        )
        retrieval_result = await self._retriever.retrieve_chunks(retrieval_request, ctx)
        self._trace_recorder.record_retrieval(
            ctx.trace_id, retrieval_request, retrieval_result
        )
        assembled_context = self._context_assembler.assemble_context(
            select_answer_messages_builder(request), retrieval_result.chunks
        )
        if not assembled_context.items:
            return build_abstained_outcome()
        run.final_context = list(assembled_context.items)
        return await self._generate_outcome(assembled_context, ctx, run)

    async def _generate_outcome(
        self,
        assembled_context: AssembledContext,
        ctx: RequestContext,
        run: AnswerRun,
    ) -> AnswerOutcome:
        context_items = assembled_context.items
        model_input = self._prompt_template.build_model_input_from_messages(
            assembled_context.messages, context_items, assembled_context.token_count
        )
        self._trace_recorder.record_model_input(ctx.trace_id, model_input)
        model_response = await self._generator.generate_response(
            model_input, self._defaults.gen_config
        )
        run.token_usage = model_response.token_usage
        self._trace_recorder.record_model_response(
            ctx.trace_id, self._generator.model_ref, model_response
        )
        validated_answer = self._answer_validator.validate_model_output(
            model_response.text, [item.source_id for item in context_items]
        )
        citations = self._citation_mapper.map_citations(
            validated_answer.source_ids, context_items
        )
        return AnswerOutcome(
            status=validated_answer.status,
            answer=validated_answer.answer,
            citations=citations,
        )

    def _build_error_outcome(
        self, ctx: RequestContext, error_code: ErrorCode
    ) -> AnswerOutcome:
        self._trace_recorder.record_failure(ctx.trace_id, error_code)
        return AnswerOutcome(
            status=AnswerStatus.ERROR,
            answer=find_error_answer(error_code),
            error_code=error_code,
        )

    def _build_meta(
        self,
        ctx: RequestContext,
        retrieval_mode: RetrievalMode,
        started_at: float,
        token_usage: TokenUsage | None,
    ) -> QueryMeta:
        model_ref = self._generator.model_ref
        return QueryMeta(
            retrieval_mode=retrieval_mode,
            latency_ms=(time.perf_counter() - started_at) * MILLISECONDS_PER_SECOND,
            input_tokens=None if token_usage is None else token_usage.input_tokens,
            output_tokens=None if token_usage is None else token_usage.output_tokens,
            cache_hit=False,
            trace_id=ctx.trace_id,
            model_name=model_ref.model_name,
            model_role=model_ref.role,
            adapter_commit_sha=model_ref.adapter_commit_sha,
            prompt_version=PROMPT_VERSION,
        )


def build_search_text(request: QueryRequest) -> str:
    if isinstance(request, FollowUpQueryRequest):
        return build_follow_up_search_text(request.pending_question, request.question)
    return request.question


def select_answer_messages_builder(request: QueryRequest) -> AnswerMessagesBuilder:
    if isinstance(request, FollowUpQueryRequest):
        pending_question = request.pending_question
        clarification_reply = request.question
        return lambda context_items: build_answer_messages(
            pending_question, context_items, clarification_reply
        )
    question = request.question
    return lambda context_items: build_answer_messages(question, context_items)


def build_abstained_outcome() -> AnswerOutcome:
    return AnswerOutcome(status=AnswerStatus.ABSTAINED, answer=NO_EVIDENCE_ANSWER)
