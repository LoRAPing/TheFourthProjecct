from types import SimpleNamespace

import pytest
from openai import AsyncOpenAI, OpenAIError, pydantic_function_tool

from kant4.finetune.evaluate.rag.errors import (
    EvaluationSetupError,
    JudgeCallFailedError,
)
from kant4.finetune.evaluate.rag.judge import OpenAiJudgeCompletionClient
from kant4.finetune.evaluate.rag.judge_output import JudgeOutput
from kant4.finetune.evaluate.rag.openai_client import create_openai_client
from kant4.finetune.evaluate.rag.ragas_metrics import build_ragas_metric_set
from kant4.util import EvaluationSettings
from tests.finetune.evaluate.rag.builders import build_judge_output
from tests.model_client.builders import build_embedder

SAMPLE_API_KEY = "sample-not-a-real-key"
SETTINGS = EvaluationSettings(model_name="sample-eval-model", max_tokens=512)


def build_sdk_client() -> AsyncOpenAI:
    return AsyncOpenAI(api_key=SAMPLE_API_KEY, max_retries=0)


def build_parse_reply(parsed: JudgeOutput | None) -> SimpleNamespace:
    message = SimpleNamespace(parsed=parsed)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


async def test_complete_judge_output_sends_strict_structured_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = build_sdk_client()
    sent: dict[str, object] = {}

    async def fake_parse(**kwargs: object) -> SimpleNamespace:
        sent.update(kwargs)
        return build_parse_reply(build_judge_output())

    monkeypatch.setattr(client.chat.completions, "parse", fake_parse)

    output = await OpenAiJudgeCompletionClient(client, SETTINGS).complete_judge_output(
        system_prompt="시스템", user_prompt="사용자"
    )

    assert output == build_judge_output()
    assert sent["model"] == "sample-eval-model"
    assert sent["response_format"] is JudgeOutput
    assert sent["reasoning_effort"] == "none"
    assert sent["max_completion_tokens"] == 512
    assert sent["timeout"] == SETTINGS.timeout_seconds
    assert sent["messages"] == [
        {"role": "system", "content": "시스템"},
        {"role": "user", "content": "사용자"},
    ]


async def test_complete_judge_output_returns_none_for_unparsed_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = build_sdk_client()

    async def fake_parse(**kwargs: object) -> SimpleNamespace:
        return build_parse_reply(None)

    monkeypatch.setattr(client.chat.completions, "parse", fake_parse)

    output = await OpenAiJudgeCompletionClient(client, SETTINGS).complete_judge_output(
        system_prompt="시스템", user_prompt="사용자"
    )

    assert output is None


async def test_complete_judge_output_wraps_sdk_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = build_sdk_client()

    async def fake_parse(**kwargs: object) -> SimpleNamespace:
        raise OpenAIError("sample failure")

    monkeypatch.setattr(client.chat.completions, "parse", fake_parse)

    with pytest.raises(JudgeCallFailedError, match="OpenAIError") as error_info:
        await OpenAiJudgeCompletionClient(client, SETTINGS).complete_judge_output(
            system_prompt="시스템", user_prompt="사용자"
        )

    assert isinstance(error_info.value.__cause__, OpenAIError)


def test_judge_output_schema_converts_to_strict_response_format() -> None:
    function = pydantic_function_tool(JudgeOutput)["function"]

    assert function.get("strict") is True
    parameters = function.get("parameters")
    assert isinstance(parameters, dict)
    assert parameters["additionalProperties"] is False
    assert parameters["required"] == ["applicability", "c1", "c2", "c3", "c4", "q"]


def test_create_openai_client_uses_key_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", SAMPLE_API_KEY)

    client = create_openai_client(SETTINGS)

    assert client.max_retries == 0
    assert client.timeout == SETTINGS.timeout_seconds


def test_create_openai_client_reports_missing_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(EvaluationSetupError, match="OPENAI_API_KEY"):
        create_openai_client(SETTINGS)


def test_build_ragas_metric_set_adds_answer_relevancy_only_with_embedder() -> None:
    client = build_sdk_client()

    without_embedder = build_ragas_metric_set(client, SETTINGS, None)
    with_embedder = build_ragas_metric_set(client, SETTINGS, build_embedder())

    assert without_embedder.answer_relevancy is None
    assert with_embedder.answer_relevancy is not None
    assert without_embedder.faithfulness is not None
    assert without_embedder.context_recall is not None
    assert without_embedder.context_precision is not None
