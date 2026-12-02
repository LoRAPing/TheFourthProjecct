import hashlib
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass

from .chat_tokenization import TrainingExample
from .jsonl_source import QaRecord


@dataclass(frozen=True)
class PreparedRow:
    row_number: int
    record: QaRecord
    example: TrainingExample


def order_training_rows(
    prepared_rows: Sequence[PreparedRow], data_seed: int, max_train_samples: int | None
) -> list[PreparedRow]:
    ordered_rows = sorted(
        prepared_rows, key=lambda prepared_row: prepared_row.row_number
    )
    random.Random(data_seed).shuffle(ordered_rows)
    if ordered_rows:
        longest_position = max(
            range(len(ordered_rows)),
            key=lambda position: len(ordered_rows[position].example.input_ids),
        )
        ordered_rows.insert(0, ordered_rows.pop(longest_position))
    return ordered_rows[:max_train_samples]


def compute_training_examples_sha256(ordered_rows: Sequence[PreparedRow]) -> str:
    serialized_examples = json.dumps(
        [
            [prepared_row.example.input_ids, prepared_row.example.labels]
            for prepared_row in ordered_rows
        ],
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized_examples.encode("utf-8")).hexdigest()
