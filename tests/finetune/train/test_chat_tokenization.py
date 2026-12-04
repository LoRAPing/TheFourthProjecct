import dataclasses
import hashlib
import json

import pytest

from kant4.finetune.train.chat_tokenization import (
    IGNORE_LABEL_ID,
    PreparedRow,
    TrainingExample,
    build_answer_target,
    build_chat_messages,
    build_plain_answer_payload,
    build_prompt_messages,
    build_training_example,
    compute_generation_budget,
    compute_system_instruction_sha256,
    compute_training_examples_sha256,
    convert_plain_answer_target,
    is_json_container_text,
    is_json_like_answer,
    list_context_source_ids,
    order_training_rows,
    render_inference_prompt,
    require_prompt_messages,
    resolve_end_of_turn_id,
    validate_answer_target,
    verify_template_alignment,
)
from kant4.finetune.train.context_headers import build_context_items
from kant4.finetune.train.jsonl_source import JsonValue, QaRecord
from kant4.finetune.train.row_exclusions import ExcludedReason
from kant4.finetune.train.settings import SftRunSettings
from kant4.rag.answering.validator import AnswerValidator
from kant4.rag.prompting import AnswerPromptTemplate, extract_source_ids
from kant4.rag.prompting.answer_prompt import render_question_block
from kant4.rag.prompting.instructions import (
    COMPANY_NAME_CLARIFICATION_MESSAGE,
    SYSTEM_INSTRUCTION,
)
from kant4.shared_model.types import ChatMessage, ContextItem
from tests.finetune.train.fakes import FakeQwenTokenizer

THINK_BLOCK_TOKEN_COUNT = 6
PLAIN_ANSWER = "10억원입니다."
CLARIFICATION_REPLY = "가나전자입니다."
RAG_ANSWER_FIELDS: dict[str, object] = {
    "status": "answered",
    "answer": PLAIN_ANSWER,
    "source_ids": ["S1"],
}
VALID_CLARIFICATION: dict[str, JsonValue] = {
    "assistant": COMPANY_NAME_CLARIFICATION_MESSAGE,
    "user_reply": CLARIFICATION_REPLY,
}
BROKEN_JSON_ANSWER = '{"status": "answered", "answer": "10억'
BRACKET_PLAIN_ANSWERS = [
    "[참고] 2024년 매출은 10억원입니다.",
    "[S1] 기준 매출은 10억원입니다.",
    "[1] 보통주 120,000주입니다.",
]


def build_rag_answer(**changed_fields: object) -> str:
    return json.dumps({**RAG_ANSWER_FIELDS, **changed_fields}, ensure_ascii=False)


def build_record(
    context: str = "매출은 10억원이다.",
    answer: str | None = None,
    clarification: JsonValue = None,
) -> QaRecord:
    return QaRecord(
        context=context,
        question="매출은 얼마인가?",
        reference_answer=build_rag_answer() if answer is None else answer,
        record_id="q-1",
        doc_id="d-1",
        company="가나전자",
        doc_type="사업보고서",
        clarification=clarification,
    )


def require_context_items(record: QaRecord) -> list[ContextItem]:
    context_items = build_context_items(record)
    assert not isinstance(context_items, ExcludedReason)
    return context_items


def build_valid_example(
    tokenizer: FakeQwenTokenizer, record: QaRecord, settings: SftRunSettings
) -> TrainingExample:
    example = build_training_example(tokenizer, record, settings)
    assert isinstance(example, TrainingExample)
    return example


def test_build_chat_messages_matches_serving_prompt_and_appends_answer() -> None:
    record = build_record()
    serving_messages = (
        AnswerPromptTemplate()
        .build_model_input(record.question, require_context_items(record))
        .messages
    )

    assert build_chat_messages(record, None) == serving_messages
    assert build_chat_messages(record, "답변") == [
        *serving_messages,
        ChatMessage(role="assistant", content="답변"),
    ]
    assert serving_messages[0].content == SYSTEM_INSTRUCTION


def test_build_chat_messages_builds_five_turns_for_clarified_record() -> None:
    record = build_record(clarification=VALID_CLARIFICATION)
    serving_reply_messages = AnswerPromptTemplate().build_model_input(
        CLARIFICATION_REPLY, require_context_items(record)
    )

    chat_messages = build_chat_messages(record, "답변")

    assert [chat_message.role for chat_message in chat_messages] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert chat_messages[1].content == render_question_block(record.question)
    assert chat_messages[2].content == COMPANY_NAME_CLARIFICATION_MESSAGE
    assert chat_messages[3] == serving_reply_messages.messages[1]
    assert extract_source_ids(chat_messages[1].content) == []
    assert list_context_source_ids(record) == ["S1"]


@pytest.mark.parametrize(
    ("clarification", "expected_detail"),
    [
        ({"assistant": "회사를 알려 주세요.", "user_reply": "가나전자"}, "고정"),
        (
            {"assistant": COMPANY_NAME_CLARIFICATION_MESSAGE, "user_reply": " "},
            "비어 있지 않은",
        ),
        ("가나전자", "두 키만"),
    ],
)
def test_build_prompt_messages_excludes_invalid_clarification(
    clarification: JsonValue, expected_detail: str
) -> None:
    excluded = build_prompt_messages(build_record(clarification=clarification))

    assert isinstance(excluded, ExcludedReason)
    assert excluded.code == "invalid_clarification"
    assert expected_detail in excluded.detail


def test_require_prompt_messages_raises_for_unconfirmed_source() -> None:
    record = dataclasses.replace(build_record(), company=None)

    excluded = build_prompt_messages(record)

    assert isinstance(excluded, ExcludedReason)
    assert excluded.code == "unconfirmed_source"
    with pytest.raises(ValueError, match="unconfirmed_source"):
        require_prompt_messages(record)


def test_build_answer_target_rewrites_validated_rag_json() -> None:
    record = build_record(answer=json.dumps(RAG_ANSWER_FIELDS, separators=(",", ":")))

    answer_target = build_answer_target(record)

    assert answer_target == build_rag_answer()
    assert isinstance(answer_target, str)
    rendered_source_ids = extract_source_ids(
        build_chat_messages(record, None)[-1].content
    )
    validated_answer = AnswerValidator().validate_model_output(
        answer_target, rendered_source_ids
    )
    assert set(json.loads(answer_target)) == {"status", "answer", "source_ids"}
    assert validated_answer.source_ids == rendered_source_ids == ["S1"]


def test_build_plain_answer_payload_marks_answered_with_one_source() -> None:
    assert build_plain_answer_payload(PLAIN_ANSWER, "S1") == RAG_ANSWER_FIELDS


@pytest.mark.parametrize(
    ("answer_text", "expected"),
    [
        (build_rag_answer(), True),
        ("[1, 2]", True),
        (f"```json\n{build_rag_answer()}\n```", True),
        ('"status": "answered"', True),
        ('설명입니다. "reason" : "S1"', True),
        ('{"foo": 1', True),
        ('[{"foo": 1', True),
        (BROKEN_JSON_ANSWER, True),
        (PLAIN_ANSWER, False),
        ('"보통주"는 120,000주입니다.', False),
        ("**거래 기간**: 2024년", False),
        *[(bracket_answer, False) for bracket_answer in BRACKET_PLAIN_ANSWERS],
    ],
)
def test_is_json_like_answer_flags_json_objects_fences_and_answer_keys(
    answer_text: str, expected: bool
) -> None:
    assert is_json_like_answer(answer_text) is expected


@pytest.mark.parametrize(
    ("answer_text", "expected"),
    [
        (build_rag_answer(), True),
        ("[1, 2]", True),
        ("[]", True),
        ('"10억원"', False),
        ("12", False),
        (BROKEN_JSON_ANSWER, False),
        *[(bracket_answer, False) for bracket_answer in BRACKET_PLAIN_ANSWERS],
    ],
)
def test_is_json_container_text_accepts_only_parsed_objects_and_arrays(
    answer_text: str, expected: bool
) -> None:
    assert is_json_container_text(answer_text) is expected


def test_validate_answer_target_rewrites_json_or_returns_invalid_answer() -> None:
    compact_answer = json.dumps(RAG_ANSWER_FIELDS, separators=(",", ":"))

    excluded = validate_answer_target(compact_answer, ["S2"])

    assert validate_answer_target(compact_answer, ["S1"]) == build_rag_answer()
    assert isinstance(excluded, ExcludedReason)
    assert excluded.code == "invalid_answer"


def test_convert_plain_answer_target_needs_one_rendered_source() -> None:
    record = build_record(answer=PLAIN_ANSWER)

    two_sources = convert_plain_answer_target(record, PLAIN_ANSWER, ["S1", "S2"])

    assert convert_plain_answer_target(record, PLAIN_ANSWER, ["S1"]) == (
        build_rag_answer()
    )
    assert isinstance(two_sources, ExcludedReason)
    assert two_sources.code == "missing_evidence"
    assert "하나가 아니다" in two_sources.detail


@pytest.mark.parametrize("clarification", [None, VALID_CLARIFICATION])
def test_build_answer_target_converts_plain_answer_to_rendered_source(
    clarification: JsonValue,
) -> None:
    record = build_record(answer=f"  {PLAIN_ANSWER}\n", clarification=clarification)

    answer_target = build_answer_target(record)

    rendered_source_ids = extract_source_ids(
        build_chat_messages(record, None)[-1].content
    )
    assert rendered_source_ids == ["S1"]
    assert answer_target == build_rag_answer(source_ids=rendered_source_ids)
    assert isinstance(answer_target, str)
    assert AnswerValidator().validate_model_output(
        answer_target, rendered_source_ids
    ).answer == (PLAIN_ANSWER)


@pytest.mark.parametrize("bracket_answer", BRACKET_PLAIN_ANSWERS)
def test_build_answer_target_converts_bracket_starting_plain_answer(
    bracket_answer: str,
) -> None:
    answer_target = build_answer_target(build_record(answer=bracket_answer))

    assert isinstance(answer_target, str)
    assert json.loads(answer_target) == {
        "status": "answered",
        "answer": bracket_answer,
        "source_ids": ["S1"],
    }
    assert (
        AnswerValidator().validate_model_output(answer_target, ["S1"]).answer
        == bracket_answer
    )


@pytest.mark.parametrize("doc_id", [None, "", "  "])
def test_build_answer_target_excludes_plain_answer_without_document_id(
    doc_id: str | None,
) -> None:
    record = dataclasses.replace(build_record(answer=PLAIN_ANSWER), doc_id=doc_id)

    excluded = build_answer_target(record)

    assert isinstance(excluded, ExcludedReason)
    assert excluded.code == "missing_evidence"
    assert "doc_id" in excluded.detail


def test_build_answer_target_excludes_plain_answer_with_unconfirmed_source() -> None:
    record = dataclasses.replace(
        build_record(answer=PLAIN_ANSWER), doc_type="정정/사업보고서"
    )

    excluded = build_answer_target(record)

    assert isinstance(excluded, ExcludedReason)
    assert excluded.code == "unconfirmed_source"


@pytest.mark.parametrize(
    ("reference_answer", "expected_detail"),
    [
        (BROKEN_JSON_ANSWER, "json_invalid"),
        ('{"foo": 1', "json_invalid"),
        ('[{"foo": 1', "json_invalid"),
        ("[1, 2]", "형식을 어겼다"),
        (build_rag_answer(source_ids=["S2"]), "S2"),
        (build_rag_answer(source_ids=[]), "형식을 어겼다"),
        (build_rag_answer(extra="x"), "형식을 어겼다"),
        (build_rag_answer(reason="S1 에 매출이 있다."), "reason"),
        (f"```json\n{build_rag_answer()}\n```", "json_invalid"),
        ('"status": "answered", "answer": "10억원입니다."', "json_invalid"),
        ('답변: {"answer": "10억원", "reason": "S1"}', "json_invalid"),
    ],
)
def test_build_answer_target_excludes_answers_failing_rag_validation(
    reference_answer: str, expected_detail: str
) -> None:
    excluded = build_answer_target(build_record(answer=reference_answer))

    assert isinstance(excluded, ExcludedReason)
    assert excluded.code == "invalid_answer"
    assert expected_detail in excluded.detail


def test_build_training_example_excludes_invalid_answer_without_tokenizing(
    fake_tokenizer: FakeQwenTokenizer, sft_settings: SftRunSettings
) -> None:
    excluded = build_training_example(
        fake_tokenizer, build_record(answer=BROKEN_JSON_ANSWER), sft_settings
    )

    assert isinstance(excluded, ExcludedReason)
    assert excluded.code == "invalid_answer"
    assert fake_tokenizer.received_template_kwargs == []


def test_compute_system_instruction_sha256_hashes_serving_instruction() -> None:
    assert compute_system_instruction_sha256() == (
        hashlib.sha256(SYSTEM_INSTRUCTION.encode("utf-8")).hexdigest()
    )


def test_render_inference_prompt_ends_with_empty_think_block(
    fake_tokenizer: FakeQwenTokenizer,
) -> None:
    prompt = render_inference_prompt(
        fake_tokenizer, build_record(), enable_thinking=False
    )

    assert prompt.thinking_flag_applied is True
    assert fake_tokenizer.received_template_kwargs == [{"enable_thinking": False}]
    assert fake_tokenizer.decode(prompt.token_ids).endswith(
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def test_render_inference_prompt_skips_flag_when_template_lacks_it() -> None:
    tokenizer = FakeQwenTokenizer(chat_template="{{ messages }}")

    prompt = render_inference_prompt(tokenizer, build_record(), enable_thinking=False)

    assert prompt.thinking_flag_applied is False
    assert tokenizer.received_template_kwargs == [{}]
    assert tokenizer.decode(prompt.token_ids).endswith("<|im_start|>assistant\n")


def test_resolve_end_of_turn_id_returns_id_or_raises(
    fake_tokenizer: FakeQwenTokenizer,
) -> None:
    assert resolve_end_of_turn_id(fake_tokenizer, "<|im_end|>") == 2
    with pytest.raises(ValueError, match="<\\|eot\\|>"):
        resolve_end_of_turn_id(fake_tokenizer, "<|eot|>")


def test_build_training_example_masks_everything_but_answer_and_end_token(
    fake_tokenizer: FakeQwenTokenizer, sft_settings: SftRunSettings
) -> None:
    record = build_record()

    example = build_valid_example(fake_tokenizer, record, sft_settings)

    prompt = render_inference_prompt(fake_tokenizer, record, False)
    assert example.input_ids[: example.prompt_length] == prompt.token_ids
    assert (
        example.labels[: example.prompt_length]
        == [IGNORE_LABEL_ID] * example.prompt_length
    )
    think_start = example.prompt_length - THINK_BLOCK_TOKEN_COUNT
    assert fake_tokenizer.decode(
        example.input_ids[think_start : example.prompt_length]
    ) == ("<think>\n\n</think>\n\n")
    assert fake_tokenizer.decode(example.input_ids[: example.prompt_length]).startswith(
        f"<|im_start|>system\n{SYSTEM_INSTRUCTION}<|im_end|>\n<|im_start|>user\n"
    )
    label_ids = example.labels[example.prompt_length :]
    assert IGNORE_LABEL_ID not in label_ids
    assert fake_tokenizer.decode(label_ids) == f"{build_rag_answer()}<|im_end|>"
    assert example.attention_mask == [1] * len(example.input_ids)


def test_build_training_example_masks_clarification_turns_and_trains_final_json(
    fake_tokenizer: FakeQwenTokenizer, sft_settings: SftRunSettings
) -> None:
    record = build_record(answer=PLAIN_ANSWER, clarification=VALID_CLARIFICATION)

    example = build_valid_example(fake_tokenizer, record, sft_settings)

    prompt_text = fake_tokenizer.decode(example.input_ids[: example.prompt_length])
    label_ids = example.labels[example.prompt_length :]
    assert (
        example.labels[: example.prompt_length]
        == [IGNORE_LABEL_ID] * example.prompt_length
    )
    assert (
        f"<|im_start|>assistant\n{COMPANY_NAME_CLARIFICATION_MESSAGE}<|im_end|>\n"
        f"<|im_start|>user\n[질문]\n{CLARIFICATION_REPLY}\n[/질문]"
    ) in prompt_text
    assert prompt_text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert IGNORE_LABEL_ID not in label_ids
    assert fake_tokenizer.decode(label_ids) == f"{build_rag_answer()}<|im_end|>"
    assert example.input_ids[example.prompt_length :] == label_ids


def build_boundary_records(
    tokenizer: FakeQwenTokenizer,
    settings: SftRunSettings,
    clarification: JsonValue,
) -> tuple[QaRecord, QaRecord]:
    base_example = build_valid_example(
        tokenizer, build_record(context="가", clarification=clarification), settings
    )
    fitting_context = "가" * (
        settings.max_total_tokens - len(base_example.input_ids) + 1
    )
    return (
        build_record(context=fitting_context, clarification=clarification),
        build_record(context=fitting_context + "가", clarification=clarification),
    )


@pytest.mark.parametrize("clarification", [None, VALID_CLARIFICATION])
def test_build_training_example_keeps_limit_and_includes_one_token_over_by_default(
    fake_tokenizer: FakeQwenTokenizer,
    sft_settings: SftRunSettings,
    clarification: JsonValue,
) -> None:
    fitting_record, overflowing_record = build_boundary_records(
        fake_tokenizer, sft_settings, clarification
    )

    fitting_example = build_valid_example(fake_tokenizer, fitting_record, sft_settings)
    overflowing_example = build_valid_example(
        fake_tokenizer, overflowing_record, sft_settings
    )

    assert sft_settings.include_over_limit_samples is True
    assert len(fitting_example.input_ids) == sft_settings.max_total_tokens == 4096
    assert len(overflowing_example.input_ids) == 4097
    assert overflowing_example.attention_mask == [1] * 4097
    assert fake_tokenizer.decode(
        overflowing_example.labels[overflowing_example.prompt_length :]
    ) == (f"{build_rag_answer()}<|im_end|>")


@pytest.mark.parametrize("clarification", [None, VALID_CLARIFICATION])
def test_build_training_example_excludes_one_token_over_when_option_is_off(
    fake_tokenizer: FakeQwenTokenizer,
    sft_settings: SftRunSettings,
    clarification: JsonValue,
) -> None:
    strict_settings = dataclasses.replace(
        sft_settings, include_over_limit_samples=False
    )
    fitting_record, overflowing_record = build_boundary_records(
        fake_tokenizer, strict_settings, clarification
    )

    fitting_example = build_training_example(
        fake_tokenizer, fitting_record, strict_settings
    )
    overflowing_example = build_training_example(
        fake_tokenizer, overflowing_record, strict_settings
    )

    assert isinstance(fitting_example, TrainingExample)
    assert len(fitting_example.input_ids) == 4096
    assert overflowing_example == ExcludedReason(
        code="token_limit", detail="합산 4097 토큰 > 상한 4096", token_count=4097
    )


@pytest.mark.parametrize("clarification", [None, VALID_CLARIFICATION])
def test_verify_template_alignment_passes_for_matching_template(
    fake_tokenizer: FakeQwenTokenizer,
    sft_settings: SftRunSettings,
    clarification: JsonValue,
) -> None:
    record = build_record(clarification=clarification)
    example = build_valid_example(fake_tokenizer, record, sft_settings)

    report = verify_template_alignment(fake_tokenizer, record, example, sft_settings)

    assert report["passed"] is True
    assert report["first_mismatch_index"] is None
    assert report["thinking_flag_applied"] is True
    assert report["example_length"] == len(example.input_ids)


def test_verify_template_alignment_reports_first_mismatch(
    sft_settings: SftRunSettings,
) -> None:
    tokenizer = FakeQwenTokenizer(think_block_on_last_assistant=False)
    record = build_record()
    example = build_valid_example(tokenizer, record, sft_settings)

    report = verify_template_alignment(tokenizer, record, example, sft_settings)

    assert report["passed"] is False
    assert report["prompt_matches_inference"] is True
    assert report["full_render_starts_with_example"] is False
    assert (
        report["first_mismatch_index"]
        == example.prompt_length - THINK_BLOCK_TOKEN_COUNT
    )


def test_verify_template_alignment_rejects_record_with_invalid_answer(
    fake_tokenizer: FakeQwenTokenizer, sft_settings: SftRunSettings
) -> None:
    example = build_valid_example(fake_tokenizer, build_record(), sft_settings)

    with pytest.raises(ValueError, match="RAG 응답 형식이 아니다"):
        verify_template_alignment(
            fake_tokenizer,
            build_record(answer=BROKEN_JSON_ANSWER),
            example,
            sft_settings,
        )


@pytest.mark.parametrize(
    ("prompt_length", "expected_max_new_tokens", "expect_skip"),
    [(100, 512, False), (4032, 64, False), (4048, 48, True), (4148, 0, True)],
)
def test_compute_generation_budget_limits_output_and_reports_skip(
    sft_settings: SftRunSettings,
    prompt_length: int,
    expected_max_new_tokens: int,
    expect_skip: bool,
) -> None:
    budget = compute_generation_budget(prompt_length, sft_settings)

    assert budget["max_new_tokens"] == expected_max_new_tokens
    assert (budget["skip_reason"] is not None) is expect_skip


def build_prepared_row(row_number: int, token_count: int) -> PreparedRow:
    return PreparedRow(
        row_number=row_number,
        record=QaRecord("지문", "질문", "답", record_id=None, doc_id=None),
        example=TrainingExample(
            input_ids=[1] * token_count,
            attention_mask=[1] * token_count,
            labels=[1] * token_count,
            prompt_length=0,
        ),
    )


def build_rows() -> list[PreparedRow]:
    return [
        build_prepared_row(row_number, 10 + row_number) for row_number in range(1, 11)
    ] + [build_prepared_row(20, 2000)]


def test_order_training_rows_is_deterministic_for_same_rows_and_seed() -> None:
    first_order = order_training_rows(
        build_rows(), data_seed=3407, max_train_samples=None
    )
    reversed_input_order = order_training_rows(
        list(reversed(build_rows())), data_seed=3407, max_train_samples=None
    )

    assert [row.row_number for row in first_order] == [
        row.row_number for row in reversed_input_order
    ]
    assert sorted(row.row_number for row in first_order) == [*range(1, 11), 20]
    assert [row.row_number for row in first_order[1:]] != list(range(1, 11))


def test_order_training_rows_puts_longest_first_and_keeps_it_when_truncating() -> None:
    ordered_rows = order_training_rows(build_rows(), data_seed=1, max_train_samples=8)

    assert len(ordered_rows) == 8
    assert ordered_rows[0].row_number == 20


def test_order_training_rows_accepts_empty_input() -> None:
    assert order_training_rows([], data_seed=3407, max_train_samples=None) == []


def test_compute_training_examples_sha256_changes_with_tokens_labels_and_order() -> (
    None
):
    rows = build_rows()
    relabeled_row = PreparedRow(
        row_number=rows[0].row_number,
        record=rows[0].record,
        example=TrainingExample(
            input_ids=rows[0].example.input_ids,
            attention_mask=rows[0].example.attention_mask,
            labels=[-100, *rows[0].example.labels[1:]],
            prompt_length=1,
        ),
    )

    base_hash = compute_training_examples_sha256(rows)

    assert base_hash == compute_training_examples_sha256(build_rows())
    assert len(base_hash) == 64
    assert compute_training_examples_sha256([relabeled_row, *rows[1:]]) != base_hash
    assert compute_training_examples_sha256(list(reversed(rows))) != base_hash
