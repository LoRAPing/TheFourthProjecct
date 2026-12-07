from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Literal, Protocol

from pydantic import ValidationError

from kant4.finetune.evaluate.rag.errors import JudgeCallFailedError
from kant4.finetune.evaluate.rag.judge_output import JudgeOutput
from kant4.finetune.evaluate.rag.judge_prompt import (
    JUDGE_SYSTEM_PROMPT,
    render_judge_input,
)
from kant4.shared_model.types.base import ContractModel
from kant4.util import EvaluationSettings

if TYPE_CHECKING:
    from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

JUDGE_REASONING_EFFORT: Literal["none"] = "none"
JUDGE_TEMPERATURE = 0
FAILURE_UNREADABLE_OUTPUT = "unreadable_output"
CALL_JUDGE_ACTION = "call_judge"


class JudgeRequest(ContractModel):
    question: str
    context_blocks: list[str]
    reference_answer: str
    answer: str
    answer_status: str


class JudgeModel(Protocol):
    async def judge_answer(self, request: JudgeRequest) -> JudgeOutput: ...


class JudgeCompletionClient(Protocol):
    async def complete_judge_output(
        self, *, system_prompt: str, user_prompt: str
    ) -> JudgeOutput | None: ...


class OpenAiJudgeCompletionClient:
    def __init__(self, client: AsyncOpenAI, settings: EvaluationSettings) -> None:
        self._client = client
        self._settings = settings

    async def complete_judge_output(
        self, *, system_prompt: str, user_prompt: str
    ) -> JudgeOutput | None:
        from openai import OpenAIError

        try:
            completion = await self._client.chat.completions.parse(
                model=self._settings.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format=JudgeOutput,
                reasoning_effort=JUDGE_REASONING_EFFORT,
                temperature=JUDGE_TEMPERATURE,
                max_completion_tokens=self._settings.max_tokens,
                timeout=self._settings.timeout_seconds,
            )
        except (OpenAIError, ValidationError) as error:
            raise JudgeCallFailedError(
                f"심사 모델 호출 실패({type(error).__name__})"
            ) from error
        parsed_output: JudgeOutput | None = completion.choices[0].message.parsed
        return parsed_output


class LlmJudge:
    def __init__(
        self, completion_client: JudgeCompletionClient, settings: EvaluationSettings
    ) -> None:
        self._completion_client = completion_client
        self._settings = settings

    async def judge_answer(self, request: JudgeRequest) -> JudgeOutput:
        user_prompt = render_judge_input(
            question=request.question,
            context_blocks=request.context_blocks,
            reference_answer=request.reference_answer,
            answer=request.answer,
            answer_status=request.answer_status,
        )
        failure_kind = FAILURE_UNREADABLE_OUTPUT
        for attempt_number in range(1, self._settings.judge_attempts + 1):
            try:
                output = await asyncio.wait_for(
                    self._completion_client.complete_judge_output(
                        system_prompt=JUDGE_SYSTEM_PROMPT, user_prompt=user_prompt
                    ),
                    self._settings.timeout_seconds,
                )
            except (JudgeCallFailedError, TimeoutError) as error:
                failure_kind = type(error).__name__
                logger.warning(
                    "심사 호출 실패 action=%s attempt=%d error=%s",
                    CALL_JUDGE_ACTION,
                    attempt_number,
                    failure_kind,
                )
                continue
            if output is not None:
                return output
            failure_kind = FAILURE_UNREADABLE_OUTPUT
        raise JudgeCallFailedError(
            f"심사 호출이 {self._settings.judge_attempts}번 모두 "
            f"실패했다({failure_kind})"
        )
