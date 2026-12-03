import pytest

from kant4.finetune.train.chat_tokenization import (
    DISCLOSURE_QA_SYSTEM_INSTRUCTION,
    IGNORE_LABEL_ID,
    ExcludedReason,
    PreparedRow,
    TrainingExample,
    build_chat_messages,
    build_disclosure_qa_user_message,
    build_training_example,
    compute_generation_budget,
    compute_training_examples_sha256,
    order_training_rows,
    render_inference_prompt,
    resolve_end_of_turn_id,
    verify_template_alignment,
)
from kant4.finetune.train.jsonl_source import QaRecord
from kant4.finetune.train.settings import SftRunSettings
from tests.finetune.train.fakes import FakeQwenTokenizer

THINK_BLOCK_TOKEN_COUNT = 6


def build_record(
    context: str = "매출은 10억원이다.", answer: str = "10억원입니다."
) -> QaRecord:
    return QaRecord(
        context=context,
        question="매출은 얼마인가?",
        reference_answer=answer,
        record_id="q-1",
        doc_id="d-1",
    )


def build_valid_example(
    tokenizer: FakeQwenTokenizer, record: QaRecord, settings: SftRunSettings
) -> TrainingExample:
    example = build_training_example(tokenizer, record, settings)
    assert isinstance(example, TrainingExample)
    return example


def test_build_chat_messages_places_instruction_context_and_answer() -> None:
    chat_messages = build_chat_messages("지문", "질문", "답변")

    assert [message["role"] for message in chat_messages] == [
        "system",
        "user",
        "assistant",
    ]
    assert chat_messages[0]["content"] == DISCLOSURE_QA_SYSTEM_INSTRUCTION
    assert (
        "지문" in chat_messages[1]["content"] and "질문" in chat_messages[1]["content"]
    )
    assert chat_messages[2]["content"] == "답변"
    assert len(build_chat_messages("지문", "질문", None)) == 2


def test_render_inference_prompt_ends_with_empty_think_block(
    fake_tokenizer: FakeQwenTokenizer,
) -> None:
    prompt = render_inference_prompt(
        fake_tokenizer, "지문", "질문", enable_thinking=False
    )

    assert prompt.thinking_flag_applied is True
    assert fake_tokenizer.received_template_kwargs == [{"enable_thinking": False}]
    assert fake_tokenizer.decode(prompt.token_ids).endswith(
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def test_render_inference_prompt_skips_flag_when_template_lacks_it() -> None:
    tokenizer = FakeQwenTokenizer(chat_template="{{ messages }}")

    prompt = render_inference_prompt(tokenizer, "지문", "질문", enable_thinking=False)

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

    prompt = render_inference_prompt(
        fake_tokenizer, record.context, record.question, False
    )
    assert example.input_ids[: example.prompt_length] == prompt.token_ids
    assert (
        example.labels[: example.prompt_length]
        == [IGNORE_LABEL_ID] * example.prompt_length
    )
    think_start = example.prompt_length - THINK_BLOCK_TOKEN_COUNT
    assert fake_tokenizer.decode(
        example.input_ids[think_start : example.prompt_length]
    ) == ("<think>\n\n</think>\n\n")
    label_ids = example.labels[example.prompt_length :]
    assert IGNORE_LABEL_ID not in label_ids
    assert fake_tokenizer.decode(label_ids) == "10억원입니다.<|im_end|>"
    assert example.attention_mask == [1] * len(example.input_ids)


def test_build_training_example_keeps_limit_and_excludes_one_token_over(
    fake_tokenizer: FakeQwenTokenizer, sft_settings: SftRunSettings
) -> None:
    base_example = build_valid_example(
        fake_tokenizer, build_record(context="가"), sft_settings
    )
    fitting_context = "가" * (
        sft_settings.max_total_tokens - len(base_example.input_ids) + 1
    )

    fitting_example = build_training_example(
        fake_tokenizer, build_record(context=fitting_context), sft_settings
    )
    overflowing_example = build_training_example(
        fake_tokenizer, build_record(context=fitting_context + "가"), sft_settings
    )

    assert isinstance(fitting_example, TrainingExample)
    assert len(fitting_example.input_ids) == sft_settings.max_total_tokens == 4096
    assert fitting_example.attention_mask == [1] * 4096
    assert overflowing_example == ExcludedReason(
        code="token_limit", detail="합산 4097 토큰 > 상한 4096", token_count=4097
    )


def test_build_training_example_excludes_empty_answer(
    fake_tokenizer: FakeQwenTokenizer, sft_settings: SftRunSettings
) -> None:
    excluded = build_training_example(
        fake_tokenizer, build_record(answer=""), sft_settings
    )

    assert excluded == ExcludedReason(code="empty_answer", detail="답변 토큰이 0개")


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


def test_system_instruction_asks_for_korean_answer_grounded_in_disclosure() -> None:
    assert "공시 지문" in DISCLOSURE_QA_SYSTEM_INSTRUCTION
    assert "한국어" in DISCLOSURE_QA_SYSTEM_INSTRUCTION


def test_build_disclosure_qa_user_message_puts_context_before_question() -> None:
    user_message = build_disclosure_qa_user_message("매출 {단위: 억원} 10", "매출은?")

    assert "매출 {단위: 억원} 10" in user_message
    assert user_message.index("매출 {단위") < user_message.index("매출은?")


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
