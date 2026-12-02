import pytest

from kant4.finetune.train.batch_verification import (
    CapturedBatch,
    compare_example_with_batch,
    compare_examples_with_batch,
)
from kant4.finetune.train.chat_tokenization import IGNORE_LABEL_ID, TrainingExample

END_OF_TURN_ID = 2
PAD_ID = 0
LONG_EXAMPLE = TrainingExample(
    input_ids=[11, 12, 13, 21, 22, END_OF_TURN_ID],
    attention_mask=[1] * 6,
    labels=[IGNORE_LABEL_ID] * 3 + [21, 22, END_OF_TURN_ID],
    prompt_length=3,
)
SHORT_ROW_IDS = [31, 32, END_OF_TURN_ID]
SHORT_EXAMPLE = TrainingExample(
    input_ids=SHORT_ROW_IDS,
    attention_mask=[1, 1, 1],
    labels=[IGNORE_LABEL_ID, 32, END_OF_TURN_ID],
    prompt_length=1,
)


def build_batch(long_row_labels: list[int], pad_side: str) -> CapturedBatch:
    padding = [PAD_ID] * 3
    short_ids = (
        SHORT_ROW_IDS + padding if pad_side == "right" else padding + SHORT_ROW_IDS
    )
    short_mask = [1, 1, 1, 0, 0, 0] if pad_side == "right" else [0, 0, 0, 1, 1, 1]
    short_labels = [
        label if mask else IGNORE_LABEL_ID
        for label, mask in zip(short_ids, short_mask, strict=True)
    ]
    return CapturedBatch(
        input_ids=[short_ids, list(LONG_EXAMPLE.input_ids)],
        attention_mask=[short_mask, [1] * 6],
        labels=[short_labels, long_row_labels],
    )


@pytest.mark.parametrize("pad_side", ["right", "left"])
def test_compare_example_with_batch_passes_for_same_tokens_and_labels(
    pad_side: str,
) -> None:
    comparison = compare_example_with_batch(
        LONG_EXAMPLE,
        build_batch(list(LONG_EXAMPLE.labels), pad_side),
        1,
        END_OF_TURN_ID,
        2048,
    )

    assert comparison["passed"] is True
    assert comparison["batch_token_count"] == comparison["example_token_count"] == 6


def test_compare_example_with_batch_strips_padding_from_shorter_row() -> None:
    short_example = TrainingExample(
        input_ids=SHORT_ROW_IDS,
        attention_mask=[1, 1, 1],
        labels=SHORT_ROW_IDS,
        prompt_length=0,
    )

    comparison = compare_example_with_batch(
        short_example,
        build_batch(list(LONG_EXAMPLE.labels), "left"),
        0,
        END_OF_TURN_ID,
        2048,
    )

    assert comparison["passed"] is True
    assert comparison["padded_length"] == 6


def test_compare_example_with_batch_detects_shifted_labels_and_token_limit() -> None:
    shifted_labels = [IGNORE_LABEL_ID] * 2 + [13, 21, 22, END_OF_TURN_ID]

    comparison = compare_example_with_batch(
        LONG_EXAMPLE, build_batch(shifted_labels, "right"), 1, END_OF_TURN_ID, 5
    )

    assert comparison["passed"] is False
    assert comparison["label_positions_match"] is False
    assert comparison["label_values_match"] is False
    assert comparison["within_token_limit"] is False
    assert comparison["input_ids_match"] is True


def test_compare_example_with_batch_detects_unmasked_padding_and_wrong_end_token() -> (
    None
):
    batch = build_batch([IGNORE_LABEL_ID] * 3 + [21, 22, 23], "right")
    batch["labels"][0] = [31, 32, END_OF_TURN_ID, PAD_ID, PAD_ID, PAD_ID]

    long_comparison = compare_example_with_batch(
        LONG_EXAMPLE, batch, 1, END_OF_TURN_ID, 2048
    )
    short_comparison = compare_example_with_batch(
        TrainingExample(SHORT_ROW_IDS, [1, 1, 1], SHORT_ROW_IDS, 0),
        batch,
        0,
        END_OF_TURN_ID,
        2048,
    )

    assert long_comparison["last_label_is_end_of_turn"] is False
    assert short_comparison["padding_labels_masked"] is False
    assert short_comparison["passed"] is False


def test_compare_examples_with_batch_checks_every_batch_row() -> None:
    batch = build_batch(list(LONG_EXAMPLE.labels), "right")
    batch["labels"][0] = [IGNORE_LABEL_ID, 32, END_OF_TURN_ID] + [IGNORE_LABEL_ID] * 3

    comparisons = compare_examples_with_batch(
        [SHORT_EXAMPLE, LONG_EXAMPLE, LONG_EXAMPLE], batch, END_OF_TURN_ID, 2048
    )

    assert [comparison["row_position"] for comparison in comparisons] == [0, 1]
    assert all(comparison["passed"] for comparison in comparisons)


def test_compare_examples_with_batch_reports_failure_beyond_first_row() -> None:
    batch = build_batch([IGNORE_LABEL_ID] * 3 + [21, 22, IGNORE_LABEL_ID], "left")
    batch["labels"][0] = [IGNORE_LABEL_ID] * 4 + [32, END_OF_TURN_ID]

    comparisons = compare_examples_with_batch(
        [SHORT_EXAMPLE, LONG_EXAMPLE], batch, END_OF_TURN_ID, 2048
    )

    assert [comparison["passed"] for comparison in comparisons] == [True, False]
    assert comparisons[1]["last_label_is_end_of_turn"] is False
