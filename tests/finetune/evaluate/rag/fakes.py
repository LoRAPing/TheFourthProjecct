import asyncio
from collections.abc import Callable, Sequence

from kant4.finetune.evaluate.rag.errors import (
    JudgeCallFailedError,
    RagasMetricCallError,
)
from kant4.finetune.evaluate.rag.judge import JudgeRequest
from kant4.finetune.evaluate.rag.judge_output import JudgeOutput
from kant4.shared_model.types import (
    AnswerStatus,
    QAResult,
    QueryRequest,
    RequestContext,
)
from tests.finetune.evaluate.rag.builders import (
    build_context_item,
    build_judge_output,
    build_response,
)

NEEDS_CLARIFICATION_ANSWER = "회사 이름을 알려 주세요."

type RagasInputs = dict[str, str | list[str]]


class FakeRagasMetrics:
    def __init__(
        self,
        faithfulness: float = 1.0,
        failing_names: frozenset[str] = frozenset(),
        delay_seconds: float = 0.0,
    ) -> None:
        self.faithfulness_value = faithfulness
        self.failing_names = failing_names
        self.delay_seconds = delay_seconds
        self.calls: list[tuple[str, RagasInputs]] = []
        self.running_count = 0
        self.peak_running_count = 0

    async def _record_call(self, name: str, inputs: RagasInputs, value: float) -> float:
        self.calls.append((name, inputs))
        self.running_count += 1
        self.peak_running_count = max(self.peak_running_count, self.running_count)
        try:
            await asyncio.sleep(self.delay_seconds)
        finally:
            self.running_count -= 1
        if name in self.failing_names:
            raise RagasMetricCallError(name)
        return value

    async def score_faithfulness(
        self, *, user_input: str, response: str, retrieved_contexts: Sequence[str]
    ) -> float:
        inputs: RagasInputs = {
            "user_input": user_input,
            "response": response,
            "retrieved_contexts": list(retrieved_contexts),
        }
        return await self._record_call("faithfulness", inputs, self.faithfulness_value)

    async def score_answer_relevancy(self, *, user_input: str, response: str) -> float:
        inputs: RagasInputs = {"user_input": user_input, "response": response}
        return await self._record_call("answer_relevancy", inputs, 0.9)

    async def score_context_recall(
        self, *, user_input: str, reference: str, retrieved_contexts: Sequence[str]
    ) -> float:
        inputs: RagasInputs = {
            "user_input": user_input,
            "reference": reference,
            "retrieved_contexts": list(retrieved_contexts),
        }
        return await self._record_call("context_recall", inputs, 0.8)

    async def score_context_precision(
        self, *, user_input: str, reference: str, retrieved_contexts: Sequence[str]
    ) -> float:
        inputs: RagasInputs = {
            "user_input": user_input,
            "reference": reference,
            "retrieved_contexts": list(retrieved_contexts),
        }
        return await self._record_call("context_precision", inputs, 0.7)


class FakeJudgeModel:
    def __init__(
        self,
        output: JudgeOutput | None = None,
        failing_questions: frozenset[str] = frozenset(),
    ) -> None:
        self.output = output or build_judge_output()
        self.failing_questions = failing_questions
        self.requests: list[JudgeRequest] = []

    async def judge_answer(self, request: JudgeRequest) -> JudgeOutput:
        self.requests.append(request)
        if request.question in self.failing_questions:
            raise JudgeCallFailedError("fake failure")
        return self.output


class FakeJudgeCompletionClient:
    def __init__(self, results: Sequence[JudgeOutput | Exception | None]) -> None:
        self._results = list(results)
        self.prompts: list[tuple[str, str]] = []

    async def complete_judge_output(
        self, *, system_prompt: str, user_prompt: str
    ) -> JudgeOutput | None:
        self.prompts.append((system_prompt, user_prompt))
        result = self._results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def build_answered_result_for(request: QueryRequest) -> QAResult:
    return QAResult(
        response=build_response(request_id=f"answer-{len(request.question)}"),
        final_context=[build_context_item()],
    )


def build_clarifying_result() -> QAResult:
    return QAResult(
        response=build_response(
            status=AnswerStatus.NEEDS_CLARIFICATION,
            answer=NEEDS_CLARIFICATION_ANSWER,
        )
    )


class FakeAnswerService:
    def __init__(
        self, responder: Callable[[QueryRequest], QAResult] | None = None
    ) -> None:
        self.requests: list[QueryRequest] = []
        self.contexts: list[RequestContext] = []
        self._responder = responder or build_answered_result_for

    async def answer_question(
        self, request: QueryRequest, ctx: RequestContext
    ) -> QAResult:
        self.requests.append(request)
        self.contexts.append(ctx)
        return self._responder(request)
