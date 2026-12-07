import hashlib
import json
from pathlib import Path

import pytest

from kant4.finetune.evaluate.judge_prompt import (
    DEFAULT_METRICS_DOCUMENT_PATH,
    build_judge_messages,
    build_judge_model_input,
    calculate_messages_hash,
    read_metrics_document,
    render_judge_system_prompt,
    render_judge_user_prompt,
)
from kant4.finetune.evaluate.judge_prompt_text import (
    CRITERION_KEYS,
    JUDGE_PROMPT_VERSION,
    NO_CLARIFICATION_REPLY_TEXT,
    QUALITY_KEY,
)
from kant4.shared_model.errors import InvalidInputError
from kant4.shared_model.types import ChatMessage
from tests.finetune.evaluate.builders import (
    SAMPLE_CLARIFICATION_REPLY,
    SAMPLE_METRICS_DOCUMENT,
    SAMPLE_MODEL_ANSWER,
    SAMPLE_PASSAGE,
    SAMPLE_QUESTION,
    SAMPLE_RECORD_ID,
    SAMPLE_REFERENCE_ANSWER,
    build_answer_to_judge,
)


def test_render_judge_system_prompt_includes_metrics_document_and_output_keys() -> None:
    system_prompt = render_judge_system_prompt(SAMPLE_METRICS_DOCUMENT)
    assert SAMPLE_METRICS_DOCUMENT in system_prompt
    for output_key in (*CRITERION_KEYS, QUALITY_KEY):
        assert f'"{output_key}": {{"evidence"' in system_prompt
    assert "경계 사례" in system_prompt


def test_render_judge_user_prompt_places_five_items_in_conversation_order() -> None:
    user_prompt = render_judge_user_prompt(
        build_answer_to_judge(clarification_reply=SAMPLE_CLARIFICATION_REPLY)
    )
    positions = [
        user_prompt.index(item)
        for item in (
            SAMPLE_QUESTION,
            f"<사용자_보완_답변>\n{SAMPLE_CLARIFICATION_REPLY}\n</사용자_보완_답변>",
            SAMPLE_PASSAGE,
            SAMPLE_REFERENCE_ANSWER,
            SAMPLE_MODEL_ANSWER,
        )
    ]
    assert positions == sorted(positions)
    assert SAMPLE_RECORD_ID not in user_prompt


def test_render_judge_user_prompt_fills_missing_clarification_reply() -> None:
    user_prompt = render_judge_user_prompt(build_answer_to_judge())
    assert (
        f"<사용자_보완_답변>\n{NO_CLARIFICATION_REPLY_TEXT}\n</사용자_보완_답변>"
        in user_prompt
    )


def test_render_judge_system_prompt_lists_five_slots_and_company_rule() -> None:
    system_prompt = render_judge_system_prompt(SAMPLE_METRICS_DOCUMENT)
    assert (
        "<질문> · <사용자_보완_답변> · <지문> · <기준_정답> · <모델_답변> 다섯 칸"
        in system_prompt
    )
    assert "<사용자_보완_답변> 에 나온 회사를 질문의 대상 회사로" in system_prompt
    assert NO_CLARIFICATION_REPLY_TEXT in system_prompt


def test_judge_prompt_version_is_judge_v2() -> None:
    assert JUDGE_PROMPT_VERSION == "judge-v2"


def test_build_judge_model_input_changes_hash_when_clarification_reply_changes() -> (
    None
):
    without_reply = build_judge_model_input(
        build_answer_to_judge(), SAMPLE_METRICS_DOCUMENT
    )
    with_reply = build_judge_model_input(
        build_answer_to_judge(clarification_reply=SAMPLE_CLARIFICATION_REPLY),
        SAMPLE_METRICS_DOCUMENT,
    )
    assert without_reply.input_hash != with_reply.input_hash


def test_render_judge_user_prompt_keeps_dollar_signs_in_answer() -> None:
    user_prompt = render_judge_user_prompt(build_answer_to_judge("$100 $answer"))
    assert "$100 $answer" in user_prompt


def test_build_judge_messages_returns_system_then_user() -> None:
    messages = build_judge_messages(build_answer_to_judge(), SAMPLE_METRICS_DOCUMENT)
    assert [message.role for message in messages] == ["system", "user"]


def test_calculate_messages_hash_returns_sha256_of_roles_and_contents() -> None:
    messages = [ChatMessage(role="user", content="질문")]
    expected_payload = json.dumps([["user", "질문"]], ensure_ascii=False)
    assert calculate_messages_hash(messages) == (
        hashlib.sha256(expected_payload.encode("utf-8")).hexdigest()
    )


def test_build_judge_model_input_sets_version_and_hash() -> None:
    model_input = build_judge_model_input(
        build_answer_to_judge(), SAMPLE_METRICS_DOCUMENT
    )
    assert model_input.prompt_version == JUDGE_PROMPT_VERSION
    assert model_input.input_hash == calculate_messages_hash(model_input.messages)
    assert model_input.chunks_used == []


def test_build_judge_model_input_changes_hash_when_answer_changes() -> None:
    first = build_judge_model_input(build_answer_to_judge(), SAMPLE_METRICS_DOCUMENT)
    second = build_judge_model_input(
        build_answer_to_judge("다른 답변"), SAMPLE_METRICS_DOCUMENT
    )
    assert first.input_hash != second.input_hash


def test_build_judge_model_input_rejects_empty_metrics_document() -> None:
    with pytest.raises(InvalidInputError, match="지표 문서"):
        build_judge_model_input(build_answer_to_judge(), "  \n")


def test_read_metrics_document_reads_committed_document() -> None:
    metrics_document = read_metrics_document()
    assert DEFAULT_METRICS_DOCUMENT_PATH.name == "evaluation_metrics.md"
    assert "C1 수치 일치" in metrics_document


def test_read_metrics_document_rejects_empty_file(tmp_path: Path) -> None:
    empty_document = tmp_path / "empty.md"
    empty_document.write_text("\n", encoding="utf-8")
    with pytest.raises(InvalidInputError, match="지표 문서"):
        read_metrics_document(empty_document)
