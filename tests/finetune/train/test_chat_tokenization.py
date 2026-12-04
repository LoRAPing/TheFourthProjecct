import dataclasses
import hashlib
import json

import pytest

from kant4.finetune.train.chat_tokenization import (
    IGNORE_LABEL_ID,
    ExcludedReason,
    PreparedRow,
    TrainingExample,
    build_answer_target,
    build_chat_messages,
    build_context_items,
    build_training_example,
    compute_generation_budget,
    compute_system_instruction_sha256,
    compute_training_examples_sha256,
    list_context_source_ids,
    order_training_rows,
    render_inference_prompt,
    resolve_end_of_turn_id,
    verify_template_alignment,
)
from kant4.finetune.train.jsonl_source import QaRecord
from kant4.finetune.train.settings import SftRunSettings
from kant4.rag.answering.validator import AnswerValidator
from kant4.rag.prompting import AnswerPromptTemplate, extract_source_ids
from kant4.rag.prompting.instructions import SYSTEM_INSTRUCTION
from kant4.shared_model.types import ChatMessage
from tests.finetune.train.fakes import FakeQwenTokenizer

THINK_BLOCK_TOKEN_COUNT = 6
RAG_ANSWER_FIELDS: dict[str, object] = {
    "status": "answered",
    "answer": "10억원입니다.",
    "source_ids": ["S1"],
}


def build_rag_answer(**changed_fields: object) -> str:
    return json.dumps({**RAG_ANSWER_FIELDS, **changed_fields}, ensure_ascii=False)


def build_record(
    context: str = "매출은 10억원이다.", answer: str | None = None
) -> QaRecord:
    return QaRecord(
        context=context,
        question="매출은 얼마인가?",
        reference_answer=build_rag_answer() if answer is None else answer,
        record_id="q-1",
        doc_id="d-1",
    )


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
        .build_model_input(record.question, build_context_items(record))
        .messages
    )

    assert build_chat_messages(record, None) == serving_messages
    assert build_chat_messages(record, "답변") == [
        *serving_messages,
        ChatMessage(role="assistant", content="답변"),
    ]
    assert serving_messages[0].content == SYSTEM_INSTRUCTION


def test_build_context_items_renders_context_as_s1_without_invented_metadata() -> None:
    record = dataclasses.replace(build_record(), record_id=None, doc_id="")

    context_items = build_context_items(record)
    user_prompt = build_chat_messages(record, None)[1].content

    assert [item.source_id for item in context_items] == ["S1"]
    assert context_items[0].chunk.source == ""
    assert (context_items[0].chunk.title, context_items[0].chunk.pages) == (None, None)
    assert "[S1] \n매출은 10억원이다." in user_prompt
    assert extract_source_ids(user_prompt) == list_context_source_ids(record) == ["S1"]


def test_build_answer_target_rewrites_validated_rag_json() -> None:
    record = build_record(answer=json.dumps(RAG_ANSWER_FIELDS, separators=(",", ":")))

    answer_target = build_answer_target(record)

    assert answer_target == build_rag_answer()
    assert isinstance(answer_target, str)
    rendered_source_ids = extract_source_ids(
        build_chat_messages(record, None)[1].content
    )
    validated_answer = AnswerValidator().validate_model_output(
        answer_target, rendered_source_ids
    )
    assert set(json.loads(answer_target)) == {"status", "answer", "source_ids"}
    assert validated_answer.source_ids == rendered_source_ids == ["S1"]


@pytest.mark.parametrize(
    ("reference_answer", "expected_detail"),
    [
        ("10억원입니다.", "형식을 어겼다"),
        (build_rag_answer(source_ids=["S2"]), "S2"),
        (build_rag_answer(source_ids=[]), "형식을 어겼다"),
        (build_rag_answer(extra="x"), "형식을 어겼다"),
        (build_rag_answer(reason="S1 에 매출이 있다."), "reason"),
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
        fake_tokenizer, build_record(answer="10억원입니다."), sft_settings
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


def build_boundary_records(
    tokenizer: FakeQwenTokenizer, settings: SftRunSettings
) -> tuple[QaRecord, QaRecord]:
    base_example = build_valid_example(tokenizer, build_record(context="가"), settings)
    fitting_context = "가" * (
        settings.max_total_tokens - len(base_example.input_ids) + 1
    )
    return (
        build_record(context=fitting_context),
        build_record(context=fitting_context + "가"),
    )


def test_build_training_example_keeps_limit_and_includes_one_token_over_by_default(
    fake_tokenizer: FakeQwenTokenizer, sft_settings: SftRunSettings
) -> None:
    fitting_record, overflowing_record = build_boundary_records(
        fake_tokenizer, sft_settings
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


def test_build_training_example_excludes_one_token_over_when_option_is_off(
    fake_tokenizer: FakeQwenTokenizer, sft_settings: SftRunSettings
) -> None:
    strict_settings = dataclasses.replace(
        sft_settings, include_over_limit_samples=False
    )
    fitting_record, overflowing_record = build_boundary_records(
        fake_tokenizer, strict_settings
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


def test_verify_template_alignment_passes_for_matching_template(
    fake_tokenizer: FakeQwenTokenizer, sft_settings: SftRunSettings
) -> None:
    record = build_record()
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
            fake_tokenizer, build_record(answer="평문"), example, sft_settings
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
