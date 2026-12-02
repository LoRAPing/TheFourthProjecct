from kant4.finetune.train.chat_tokenization import TrainingExample
from kant4.finetune.train.jsonl_source import QaRecord
from kant4.finetune.train.sample_selection import (
    PreparedRow,
    compute_training_examples_sha256,
    order_training_rows,
)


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
