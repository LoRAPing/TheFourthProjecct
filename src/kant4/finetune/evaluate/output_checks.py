import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypedDict

from kant4.finetune.evaluate.judging import extract_json_text
from kant4.finetune.train.jsonl_source import JsonObject, JsonValue

ANSWER_TEXT_KEY = "answer_text"
SKIP_REASON_KEY = "skip_reason"
RAG_JSON_VALID_KEY = "rag_json_valid"
STOPPED_BY_END_TOKEN_KEY = "stopped_by_end_token"
GENERATED_TOKEN_COUNT_KEY = "generated_token_count"
PROMPT_LENGTH_KEY = "prompt_length"
ANSWER_FIELD = "answer"
STATUS_FIELD = "status"
UNPARSED_STATUS_LABEL = "unparsed"


@dataclass(frozen=True)
class GeneratedAnswerFields:
    status: str | None
    answer: str | None


class MachineCheckSummary(TypedDict):
    total_rows: int
    skipped_rows: int
    generated_rows: int
    rag_json_valid_rows: int
    rag_json_invalid_rows: int
    status_counts: dict[str, int]
    stopped_by_end_token_rows: int
    not_stopped_rows: int
    mean_generated_tokens: float | None
    max_generated_tokens: int | None
    training_max_total_tokens: int
    include_over_limit_samples: bool
    prompt_over_training_length_rows: int


def read_optional_text_field(line: Mapping[str, JsonValue], key: str) -> str | None:
    field_value = line.get(key)
    return field_value if isinstance(field_value, str) else None


def read_bool_field_or_false(line: Mapping[str, JsonValue], key: str) -> bool:
    return line.get(key) is True


def read_int_field_or_zero(line: Mapping[str, JsonValue], key: str) -> int:
    field_value = line.get(key)
    if isinstance(field_value, int) and not isinstance(field_value, bool):
        return field_value
    return 0


def read_generated_answer_fields(answer_text: str) -> GeneratedAnswerFields:
    try:
        parsed_value: JsonValue = json.loads(extract_json_text(answer_text))
    except json.JSONDecodeError:
        return GeneratedAnswerFields(status=None, answer=None)
    if not isinstance(parsed_value, dict):
        return GeneratedAnswerFields(status=None, answer=None)
    return GeneratedAnswerFields(
        status=read_optional_text_field(parsed_value, STATUS_FIELD),
        answer=read_optional_text_field(parsed_value, ANSWER_FIELD),
    )


def extract_answer_field_or_raw_text(answer_text: str) -> str:
    answer_field = read_generated_answer_fields(answer_text).answer
    return answer_text if answer_field is None else answer_field


def select_judged_model_answer(generation_line: Mapping[str, JsonValue]) -> str | None:
    answer_text = read_optional_text_field(generation_line, ANSWER_TEXT_KEY)
    if answer_text is None:
        return None
    return extract_answer_field_or_raw_text(answer_text)


def count_answer_statuses(generated_lines: Sequence[JsonObject]) -> dict[str, int]:
    status_counter: Counter[str] = Counter()
    for line in generated_lines:
        answer_text = read_optional_text_field(line, ANSWER_TEXT_KEY) or ""
        status = read_generated_answer_fields(answer_text).status
        status_counter[UNPARSED_STATUS_LABEL if status is None else status] += 1
    return dict(sorted(status_counter.items()))


def count_prompts_over_training_length(
    generation_lines: Sequence[JsonObject], training_max_total_tokens: int
) -> int:
    return sum(
        read_int_field_or_zero(line, PROMPT_LENGTH_KEY) > training_max_total_tokens
        for line in generation_lines
    )


def summarize_machine_checks(
    generation_lines: Sequence[JsonObject],
    training_max_total_tokens: int,
    include_over_limit_samples: bool,
) -> MachineCheckSummary:
    generated_lines = [
        line for line in generation_lines if line.get(SKIP_REASON_KEY) is None
    ]
    token_counts = [
        read_int_field_or_zero(line, GENERATED_TOKEN_COUNT_KEY)
        for line in generated_lines
    ]
    valid_rows = sum(
        read_bool_field_or_false(line, RAG_JSON_VALID_KEY) for line in generated_lines
    )
    stopped_rows = sum(
        read_bool_field_or_false(line, STOPPED_BY_END_TOKEN_KEY)
        for line in generated_lines
    )
    return MachineCheckSummary(
        total_rows=len(generation_lines),
        skipped_rows=len(generation_lines) - len(generated_lines),
        generated_rows=len(generated_lines),
        rag_json_valid_rows=valid_rows,
        rag_json_invalid_rows=len(generated_lines) - valid_rows,
        status_counts=count_answer_statuses(generated_lines),
        stopped_by_end_token_rows=stopped_rows,
        not_stopped_rows=len(generated_lines) - stopped_rows,
        mean_generated_tokens=(
            sum(token_counts) / len(token_counts) if token_counts else None
        ),
        max_generated_tokens=max(token_counts) if token_counts else None,
        training_max_total_tokens=training_max_total_tokens,
        include_over_limit_samples=include_over_limit_samples,
        prompt_over_training_length_rows=count_prompts_over_training_length(
            generation_lines, training_max_total_tokens
        ),
    )
