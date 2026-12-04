import dataclasses
from pathlib import Path

import pytest
from huggingface_hub import try_to_load_from_cache
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from kant4.finetune.train.batch_verification import compare_examples_with_batch
from kant4.finetune.train.chat_tokenization import (
    IGNORE_LABEL_ID,
    TrainingExample,
    build_answer_target,
    build_training_example,
    render_inference_prompt,
    resolve_end_of_turn_id,
    verify_template_alignment,
)
from kant4.finetune.train.jsonl_source import QaRecord
from kant4.finetune.train.row_exclusions import ExcludedReason
from kant4.finetune.train.settings import SftRunSettings
from kant4.finetune.train.sft_training import build_recording_collator
from kant4.rag.prompting.instructions import COMPANY_NAME_CLARIFICATION_MESSAGE
from tests.finetune.train.conftest import SMOKE_RAG_ANSWER

QWEN3_REPO_ID = "Qwen/Qwen3-14B"
QWEN3_REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"
QWEN3_TOKENIZER_TYPE = "qwen2"
QWEN3_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")
QWEN3_MIN_VOCAB_SIZE = 150_000
END_OF_TURN_TOKEN = "<|im_end|>"
EMPTY_THINK_BLOCK = "<think>\n\n</think>\n\n"
USER_TURN_START = "<|im_start|>user\n"
THREE_TURN_RECORD = QaRecord(
    context="### 3. 소각 예정일\n- 2025-07-31",
    question="가나전자의 주식 소각 예정일은?",
    reference_answer="소각 예정일은 2025년 7월 31일입니다.",
    record_id="three-turn",
    doc_id="90001",
    company="가나전자",
    doc_type="주식소각결정",
)
FIVE_TURN_RECORD = dataclasses.replace(
    THREE_TURN_RECORD,
    context="당기 매출액은 전기 대비 12.5% 증가했다.",
    question="당기 매출액 증가율은?",
    reference_answer=SMOKE_RAG_ANSWER,
    record_id="five-turn",
    doc_type="사업보고서",
    clarification={
        "assistant": COMPANY_NAME_CLARIFICATION_MESSAGE,
        "user_reply": "가나전자입니다.",
    },
)
QWEN3_SETTINGS = SftRunSettings(dataset_path="unused.jsonl", dataset_type="raw_test")


def list_uncached_tokenizer_files() -> list[str]:
    return [
        file_name
        for file_name in QWEN3_TOKENIZER_FILES
        if not isinstance(
            try_to_load_from_cache(QWEN3_REPO_ID, file_name, revision=QWEN3_REVISION),
            str,
        )
    ]


@pytest.fixture(scope="module")
def qwen3_tokenizer() -> PreTrainedTokenizerBase:
    uncached_files = list_uncached_tokenizer_files()
    if uncached_files:
        pytest.skip(f"Qwen3 토크나이저 파일이 로컬 캐시에 없다: {uncached_files}")
    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
        QWEN3_REPO_ID,
        revision=QWEN3_REVISION,
        local_files_only=True,
        tokenizer_type=QWEN3_TOKENIZER_TYPE,
    )
    return tokenizer


def test_qwen3_tokenizer_is_the_cached_chat_tokenizer(
    qwen3_tokenizer: PreTrainedTokenizerBase,
) -> None:
    assert qwen3_tokenizer.chat_template is not None
    assert len(qwen3_tokenizer) > QWEN3_MIN_VOCAB_SIZE
    assert qwen3_tokenizer.convert_tokens_to_ids(END_OF_TURN_TOKEN) != (
        qwen3_tokenizer.unk_token_id
    )


def require_training_example(
    tokenizer: PreTrainedTokenizerBase, record: QaRecord
) -> TrainingExample:
    example = build_training_example(tokenizer, record, QWEN3_SETTINGS)
    assert not isinstance(example, ExcludedReason)
    return example


def decode_token_ids(tokenizer: PreTrainedTokenizerBase, token_ids: list[int]) -> str:
    decoded_text = tokenizer.decode(token_ids)
    assert isinstance(decoded_text, str)
    return decoded_text


def decode_prompt_and_labels(
    tokenizer: PreTrainedTokenizerBase, example: TrainingExample
) -> tuple[str, str]:
    return (
        decode_token_ids(tokenizer, example.input_ids[: example.prompt_length]),
        decode_token_ids(tokenizer, example.labels[example.prompt_length :]),
    )


@pytest.mark.parametrize(
    ("record", "expected_user_turns"),
    [(THREE_TURN_RECORD, 1), (FIVE_TURN_RECORD, 2)],
    ids=["three_turn", "five_turn"],
)
def test_qwen3_template_masks_prompt_and_labels_only_final_json_and_end_token(
    qwen3_tokenizer: PreTrainedTokenizerBase,
    record: QaRecord,
    expected_user_turns: int,
) -> None:
    example = require_training_example(qwen3_tokenizer, record)

    prompt_text, label_text = decode_prompt_and_labels(qwen3_tokenizer, example)
    alignment = verify_template_alignment(
        qwen3_tokenizer, record, example, QWEN3_SETTINGS
    )
    assert example.labels[: example.prompt_length] == (
        [IGNORE_LABEL_ID] * example.prompt_length
    )
    assert (
        example.labels[example.prompt_length :]
        == (example.input_ids[example.prompt_length :])
    )
    assert label_text == f"{build_answer_target(record)}{END_OF_TURN_TOKEN}"
    assert prompt_text.endswith(f"<|im_start|>assistant\n{EMPTY_THINK_BLOCK}")
    assert prompt_text.count(USER_TURN_START) == expected_user_turns
    assert alignment["passed"] is True


def test_qwen3_template_keeps_clarification_turn_inside_masked_prompt(
    qwen3_tokenizer: PreTrainedTokenizerBase,
) -> None:
    example = require_training_example(qwen3_tokenizer, FIVE_TURN_RECORD)

    prompt_text, label_text = decode_prompt_and_labels(qwen3_tokenizer, example)
    first_user_turn = prompt_text.split(USER_TURN_START)[1]
    assert (
        f"<|im_start|>assistant\n{COMPANY_NAME_CLARIFICATION_MESSAGE}"
        f"{END_OF_TURN_TOKEN}"
    ) in prompt_text
    assert prompt_text.count("<think>") == 1
    assert "[검색 자료]" not in first_user_turn
    assert prompt_text.rsplit(USER_TURN_START, 1)[1].startswith(
        "[질문]\n가나전자입니다.\n[/질문]"
    )
    assert COMPANY_NAME_CLARIFICATION_MESSAGE not in label_text


@pytest.mark.parametrize(
    "record", [THREE_TURN_RECORD, FIVE_TURN_RECORD], ids=["three_turn", "five_turn"]
)
def test_qwen3_saved_tokenizer_renders_same_inference_prompt_as_training(
    qwen3_tokenizer: PreTrainedTokenizerBase, record: QaRecord, tmp_path: Path
) -> None:
    example = require_training_example(qwen3_tokenizer, record)
    qwen3_tokenizer.save_pretrained(str(tmp_path))
    reloaded_tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
        str(tmp_path)
    )

    inference_prompt = render_inference_prompt(
        reloaded_tokenizer, record, QWEN3_SETTINGS.enable_thinking
    )

    assert inference_prompt.token_ids == example.input_ids[: example.prompt_length]


def test_qwen3_collator_masks_padding_for_three_and_five_turn_rows(
    qwen3_tokenizer: PreTrainedTokenizerBase,
) -> None:
    examples = [
        require_training_example(qwen3_tokenizer, record)
        for record in (THREE_TURN_RECORD, FIVE_TURN_RECORD)
    ]
    collator = build_recording_collator(qwen3_tokenizer)

    collator(
        [
            {
                "input_ids": example.input_ids,
                "attention_mask": example.attention_mask,
                "labels": example.labels,
            }
            for example in examples
        ]
    )

    captured_batch = collator.captured_batch
    assert captured_batch is not None
    comparisons = compare_examples_with_batch(
        examples,
        captured_batch,
        resolve_end_of_turn_id(qwen3_tokenizer, END_OF_TURN_TOKEN),
        QWEN3_SETTINGS.max_total_tokens,
    )
    assert [comparison["passed"] for comparison in comparisons] == [True, True]
    assert any(
        comparison["padded_length"] > comparison["example_token_count"]
        for comparison in comparisons
    )
