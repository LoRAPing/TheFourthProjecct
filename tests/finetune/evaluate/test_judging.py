import pytest
from pydantic import SecretStr

from kant4.finetune.evaluate.judge_prompt_text import JUDGE_PROMPT_VERSION
from kant4.finetune.evaluate.judge_settings import (
    JudgeRunSettings,
    build_judge_gen_config,
    create_run_judge,
)
from kant4.finetune.evaluate.judging import (
    AnswerJudgement,
    JudgingFailure,
    extract_json_text,
    judge_answer,
    parse_answer_judgement,
)
from kant4.model_client import factory
from kant4.model_client.judge import TransportBackedJudge
from kant4.model_client.transports import (
    ChatReply,
    ChatRequest,
    ChatResponseFormatError,
    ChatTransport,
    FakeChatTransport,
)
from kant4.shared_model.types import GenConfig, ModelRef, ModelRole
from kant4.util import ChatModelSettings, ModelEndpointSettings, TransportKind
from tests.finetune.evaluate.builders import (
    SAMPLE_METRICS_DOCUMENT,
    SAMPLE_RECORD_ID,
    build_answer_to_judge,
    build_judgement_reply_text,
)

JUDGE_TIMEOUT_SECONDS = 30.0
JUDGE_MAX_NEW_TOKENS = 2048


def build_fake_judge(*reply_texts: str) -> TransportBackedJudge:
    return TransportBackedJudge(
        FakeChatTransport([ChatReply(text=text) for text in reply_texts]),
        ModelRef(role=ModelRole.JUDGE, model_name="fake-judge-model"),
        JUDGE_TIMEOUT_SECONDS,
    )


def build_gen_config() -> GenConfig:
    return GenConfig(do_sample=False, max_new_tokens=JUDGE_MAX_NEW_TOKENS)


async def test_judge_answer_returns_parsed_judgement() -> None:
    judge = build_fake_judge(build_judgement_reply_text())
    outcome = await judge_answer(
        judge, build_answer_to_judge(), SAMPLE_METRICS_DOCUMENT, build_gen_config()
    )
    assert outcome.failure is None
    assert outcome.judgement is not None
    assert outcome.judgement.numeric_match.verdict == "pass"
    assert outcome.judgement.content_match.verdict == "na"
    assert outcome.judgement.quality.score == 5
    assert outcome.record_id == SAMPLE_RECORD_ID
    assert outcome.prompt_version == JUDGE_PROMPT_VERSION
    assert outcome.judge_model.model_name == "fake-judge-model"
    assert outcome.response_status == "completed"


async def test_judge_answer_accepts_reply_wrapped_in_json_code_block() -> None:
    fenced_reply = f"채점 결과\n```json\n{build_judgement_reply_text()}\n```\n"
    outcome = await judge_answer(
        build_fake_judge(fenced_reply),
        build_answer_to_judge(),
        SAMPLE_METRICS_DOCUMENT,
        build_gen_config(),
    )
    assert outcome.judgement is not None
    assert outcome.raw_text == fenced_reply


async def test_judge_answer_returns_failure_for_broken_json() -> None:
    broken_reply = '{"C1": {"evidence": "근거", "verdict": '
    outcome = await judge_answer(
        build_fake_judge(broken_reply),
        build_answer_to_judge(),
        SAMPLE_METRICS_DOCUMENT,
        build_gen_config(),
    )
    assert outcome.judgement is None
    assert outcome.failure is not None
    assert outcome.failure.kind == "json_invalid"
    assert outcome.raw_text == broken_reply


@pytest.mark.parametrize("quality_score", [0, 6, "다섯"])
async def test_judge_answer_returns_failure_for_quality_score_out_of_range(
    quality_score: object,
) -> None:
    outcome = await judge_answer(
        build_fake_judge(build_judgement_reply_text(quality_score=quality_score)),
        build_answer_to_judge(),
        SAMPLE_METRICS_DOCUMENT,
        build_gen_config(),
    )
    assert outcome.judgement is None
    assert outcome.failure is not None
    assert outcome.failure.kind == "schema_invalid"
    assert "Q.score" in outcome.failure.detail


async def test_judge_answer_returns_failure_for_unknown_verdict() -> None:
    outcome = await judge_answer(
        build_fake_judge(build_judgement_reply_text(numeric_verdict="maybe")),
        build_answer_to_judge(),
        SAMPLE_METRICS_DOCUMENT,
        build_gen_config(),
    )
    assert outcome.failure is not None
    assert outcome.failure.kind == "schema_invalid"
    assert "C1.verdict" in outcome.failure.detail


async def test_judge_answer_records_unusable_reply_as_failure() -> None:
    def raise_format_error(request: ChatRequest) -> ChatReply:
        raise ChatResponseFormatError("생성 응답 형식이 맞지 않는다 (빈 content)")

    judge = TransportBackedJudge(
        FakeChatTransport(reply_rule=raise_format_error),
        ModelRef(role=ModelRole.JUDGE, model_name="fake-judge-model"),
        JUDGE_TIMEOUT_SECONDS,
    )
    outcome = await judge_answer(
        judge, build_answer_to_judge(), SAMPLE_METRICS_DOCUMENT, build_gen_config()
    )
    assert outcome.judgement is None
    assert outcome.failure is not None
    assert outcome.failure.kind == "reply_unusable"
    assert "ChatResponseFormatError" in outcome.failure.detail
    assert "빈 content" in outcome.failure.detail
    assert outcome.raw_text == ""
    assert outcome.response_status == "unusable"
    assert outcome.prompt_version == JUDGE_PROMPT_VERSION
    assert outcome.input_hash
    assert outcome.judge_model.model_name == "fake-judge-model"


async def test_judge_answer_continues_after_failed_reply() -> None:
    judge = build_fake_judge("응답 아님", build_judgement_reply_text())
    outcomes = [
        await judge_answer(
            judge, build_answer_to_judge(), SAMPLE_METRICS_DOCUMENT, build_gen_config()
        )
        for _ in range(2)
    ]
    assert [outcome.failure is None for outcome in outcomes] == [False, True]


def test_parse_answer_judgement_reports_empty_reply() -> None:
    parsed = parse_answer_judgement("  \n")
    assert isinstance(parsed, JudgingFailure)
    assert parsed.kind == "empty_reply"


def test_parse_answer_judgement_rejects_non_object_json() -> None:
    parsed = parse_answer_judgement("[1, 2]")
    assert isinstance(parsed, JudgingFailure)
    assert parsed.kind == "schema_invalid"


def test_parse_answer_judgement_reads_plain_json() -> None:
    parsed = parse_answer_judgement(build_judgement_reply_text())
    assert isinstance(parsed, AnswerJudgement)


@pytest.mark.parametrize(
    ("reply_text", "expected_json_text"),
    [
        ('  {"a": 1}\n', '{"a": 1}'),
        ('```json\n{"a": 1}\n```', '{"a": 1}'),
        ('```\n{"a": 1}\n```', '{"a": 1}'),
    ],
)
def test_extract_json_text_strips_code_fence(
    reply_text: str, expected_json_text: str
) -> None:
    assert extract_json_text(reply_text) == expected_json_text


@pytest.mark.parametrize("model_name", ["judge-model-a", "judge-model-b"])
async def test_judge_answer_records_model_name_from_run_settings(
    model_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_transport = FakeChatTransport([ChatReply(text=build_judgement_reply_text())])

    def return_fake_transport(
        settings: ChatModelSettings, role: ModelRole
    ) -> ChatTransport:
        return fake_transport

    monkeypatch.setattr(factory, "create_chat_transport", return_fake_transport)
    run_settings = JudgeRunSettings(
        endpoint=ModelEndpointSettings(
            transport=TransportKind.OPENAI,
            base_url="https://api.openai.invalid",
            model_name=model_name,
            api_token=SecretStr("sample-value"),
        )
    )
    outcome = await judge_answer(
        create_run_judge(run_settings),
        build_answer_to_judge(),
        SAMPLE_METRICS_DOCUMENT,
        build_judge_gen_config(run_settings),
    )
    assert outcome.judge_model.model_name == model_name
    assert fake_transport.received_requests[0].model_name == model_name
    assert fake_transport.received_requests[0].temperature is None
