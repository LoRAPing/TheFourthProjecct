import pytest

from kant4.finetune.train.chat_tokenization import (
    IGNORE_LABEL_ID,
    ExcludedReason,
    TrainingExample,
    build_chat_messages,
    build_training_example,
    compute_generation_budget,
    render_inference_prompt,
    resolve_end_of_turn_id,
    verify_template_alignment,
)
from kant4.finetune.train.jsonl_source import QaRecord
from kant4.finetune.train.prompts import DISCLOSURE_QA_SYSTEM_INSTRUCTION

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


def build_valid_example(tokenizer, record, settings) -> TrainingExample:
    example = build_training_example(tokenizer, record, settings)
    assert isinstance(example, TrainingExample)
    return example


def test_build_chat_messages_places_instruction_context_and_answer():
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


def test_render_inference_prompt_ends_with_empty_think_block(fake_tokenizer):
    prompt = render_inference_prompt(
        fake_tokenizer, "지문", "질문", enable_thinking=False
    )

    assert prompt.thinking_flag_applied is True
    assert fake_tokenizer.received_template_kwargs == [{"enable_thinking": False}]
    assert fake_tokenizer.decode(prompt.token_ids).endswith(
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def test_render_inference_prompt_skips_flag_when_template_lacks_it(
    fake_tokenizer_class,
):
    tokenizer = fake_tokenizer_class(chat_template="{{ messages }}")

    prompt = render_inference_prompt(tokenizer, "지문", "질문", enable_thinking=False)

    assert prompt.thinking_flag_applied is False
    assert tokenizer.received_template_kwargs == [{}]
    assert tokenizer.decode(prompt.token_ids).endswith("<|im_start|>assistant\n")


def test_resolve_end_of_turn_id_returns_id_or_raises(fake_tokenizer):
    assert resolve_end_of_turn_id(fake_tokenizer, "<|im_end|>") == 2
    with pytest.raises(ValueError, match="<\\|eot\\|>"):
        resolve_end_of_turn_id(fake_tokenizer, "<|eot|>")


def test_build_training_example_masks_everything_but_answer_and_end_token(
    fake_tokenizer, sft_settings
):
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


def test_build_training_example_excludes_rows_over_token_limit(
    fake_tokenizer, sft_settings
):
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
    assert len(fitting_example.input_ids) == sft_settings.max_total_tokens == 2048
    assert isinstance(overflowing_example, ExcludedReason)
    assert overflowing_example.code == "token_limit"
    assert "2049" in overflowing_example.detail


def test_build_training_example_excludes_empty_answer(fake_tokenizer, sft_settings):
    excluded = build_training_example(
        fake_tokenizer, build_record(answer=""), sft_settings
    )

    assert excluded == ExcludedReason(code="empty_answer", detail="답변 토큰이 0개")


def test_verify_template_alignment_passes_for_matching_template(
    fake_tokenizer, sft_settings
):
    record = build_record()
    example = build_valid_example(fake_tokenizer, record, sft_settings)

    report = verify_template_alignment(fake_tokenizer, record, example, sft_settings)

    assert report["passed"] is True
    assert report["first_mismatch_index"] is None
    assert report["thinking_flag_applied"] is True
    assert report["example_length"] == len(example.input_ids)


def test_verify_template_alignment_reports_first_mismatch(
    fake_tokenizer_class, sft_settings
):
    tokenizer = fake_tokenizer_class(think_block_on_last_assistant=False)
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
    [(100, 512, False), (1984, 64, False), (2000, 48, True), (2100, 0, True)],
)
def test_compute_generation_budget_limits_output_and_reports_skip(
    sft_settings, prompt_length, expected_max_new_tokens, expect_skip
):
    budget = compute_generation_budget(prompt_length, sft_settings)

    assert budget["max_new_tokens"] == expected_max_new_tokens
    assert (budget["skip_reason"] is not None) is expect_skip
