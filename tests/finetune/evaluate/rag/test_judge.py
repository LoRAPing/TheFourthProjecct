import asyncio

import pytest

from kant4.finetune.evaluate.rag.errors import JudgeCallFailedError
from kant4.finetune.evaluate.rag.judge import JudgeRequest, LlmJudge
from kant4.finetune.evaluate.rag.judge_output import JudgeOutput
from kant4.util import EvaluationSettings
from tests.finetune.evaluate.rag.builders import build_judge_output
from tests.finetune.evaluate.rag.fakes import FakeJudgeCompletionClient

JUDGE_REQUEST = JudgeRequest(
    question="질문",
    context_blocks=["[S1] 문서\n지문"],
    reference_answer="정답",
    answer="답변",
    answer_status="answered",
)


class SlowJudgeCompletionClient:
    async def complete_judge_output(
        self, *, system_prompt: str, user_prompt: str
    ) -> JudgeOutput | None:
        await asyncio.sleep(1.0)
        return build_judge_output()


async def test_judge_answer_returns_output_and_sends_prompt_regions() -> None:
    client = FakeJudgeCompletionClient([build_judge_output()])
    judge = LlmJudge(client, EvaluationSettings())

    output = await judge.judge_answer(JUDGE_REQUEST)

    assert output == build_judge_output()
    system_prompt, user_prompt = client.prompts[0]
    assert "채점" in system_prompt
    assert "<question>\n질문\n</question>" in user_prompt


async def test_judge_answer_retries_after_a_failed_call() -> None:
    client = FakeJudgeCompletionClient(
        [JudgeCallFailedError("first"), build_judge_output()]
    )
    judge = LlmJudge(client, EvaluationSettings(judge_attempts=2))

    output = await judge.judge_answer(JUDGE_REQUEST)

    assert output == build_judge_output()
    assert len(client.prompts) == 2


async def test_judge_answer_retries_after_unreadable_output() -> None:
    client = FakeJudgeCompletionClient([None, build_judge_output()])
    judge = LlmJudge(client, EvaluationSettings(judge_attempts=2))

    assert await judge.judge_answer(JUDGE_REQUEST) == build_judge_output()


async def test_judge_answer_raises_after_every_attempt_failed() -> None:
    client = FakeJudgeCompletionClient([None, JudgeCallFailedError("again")])
    judge = LlmJudge(client, EvaluationSettings(judge_attempts=2))

    with pytest.raises(JudgeCallFailedError, match="2번"):
        await judge.judge_answer(JUDGE_REQUEST)
    assert len(client.prompts) == 2


async def test_judge_answer_gives_up_when_the_call_exceeds_the_timeout() -> None:
    judge = LlmJudge(
        SlowJudgeCompletionClient(),
        EvaluationSettings(timeout_seconds=0.01, judge_attempts=1),
    )

    with pytest.raises(JudgeCallFailedError):
        await judge.judge_answer(JUDGE_REQUEST)
