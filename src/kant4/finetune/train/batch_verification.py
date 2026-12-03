"""첫 배치의 패딩과 라벨이 전처리 결과와 같은지 대조"""
# 설계상 검증에 필요. 콜레이더와 함께 sft_training.py에 둘수도 있음

from collections.abc import Sequence
from typing import TypedDict

from .chat_tokenization import IGNORE_LABEL_ID, TrainingExample


class CapturedBatch(TypedDict):
    input_ids: list[list[int]]
    attention_mask: list[list[int]]
    labels: list[list[int]]


class BatchComparison(TypedDict):
    passed: bool
    row_position: int
    example_token_count: int
    batch_token_count: int
    padded_length: int
    token_count_matches: bool
    input_ids_match: bool
    label_positions_match: bool
    label_values_match: bool
    last_label_is_end_of_turn: bool
    padding_labels_masked: bool
    within_token_limit: bool


def _keep_attended_values(values: list[int], attention_mask: list[int]) -> list[int]:
    return [
        value for value, mask in zip(values, attention_mask, strict=True) if mask == 1
    ]


def _list_label_positions(labels: list[int]) -> list[int]:
    return [
        position for position, label in enumerate(labels) if label != IGNORE_LABEL_ID
    ]


def compare_example_with_batch(
    example: TrainingExample,
    captured_batch: CapturedBatch,
    row_position: int,
    end_of_turn_id: int,
    max_total_tokens: int,
) -> BatchComparison:
    attention_mask = captured_batch["attention_mask"][row_position]
    batch_labels = captured_batch["labels"][row_position]
    unpadded_input_ids = _keep_attended_values(
        captured_batch["input_ids"][row_position], attention_mask
    )
    unpadded_labels = _keep_attended_values(batch_labels, attention_mask)
    padding_labels = [
        label
        for label, mask in zip(batch_labels, attention_mask, strict=True)
        if mask != 1
    ]
    batch_label_positions = _list_label_positions(unpadded_labels)
    token_count_matches = len(unpadded_input_ids) == len(example.input_ids)
    input_ids_match = unpadded_input_ids == example.input_ids
    label_positions_match = batch_label_positions == _list_label_positions(
        example.labels
    )
    label_values_match = unpadded_labels == example.labels
    last_label_is_end_of_turn = (
        bool(batch_label_positions)
        and unpadded_labels[batch_label_positions[-1]] == end_of_turn_id
    )
    padding_labels_masked = all(label == IGNORE_LABEL_ID for label in padding_labels)
    within_token_limit = len(unpadded_input_ids) <= max_total_tokens
    return BatchComparison(
        passed=token_count_matches
        and input_ids_match
        and label_positions_match
        and label_values_match
        and last_label_is_end_of_turn
        and padding_labels_masked
        and within_token_limit,
        row_position=row_position,
        example_token_count=len(example.input_ids),
        batch_token_count=len(unpadded_input_ids),
        padded_length=len(attention_mask),
        token_count_matches=token_count_matches,
        input_ids_match=input_ids_match,
        label_positions_match=label_positions_match,
        label_values_match=label_values_match,
        last_label_is_end_of_turn=last_label_is_end_of_turn,
        padding_labels_masked=padding_labels_masked,
        within_token_limit=within_token_limit,
    )


def compare_examples_with_batch(
    examples: Sequence[TrainingExample],
    captured_batch: CapturedBatch,
    end_of_turn_id: int,
    max_total_tokens: int,
) -> list[BatchComparison]:
    compared_row_count = min(len(examples), len(captured_batch["input_ids"]))
    return [
        compare_example_with_batch(
            examples[row_position],
            captured_batch,
            row_position,
            end_of_turn_id,
            max_total_tokens,
        )
        for row_position in range(compared_row_count)
    ]
