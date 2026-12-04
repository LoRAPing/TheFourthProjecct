import hashlib
import json
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, TypedDict

from kant4.rag.answering.validator import AnswerValidator
from kant4.rag.prompting import build_answer_messages, extract_source_ids
from kant4.rag.prompting.instructions import SYSTEM_INSTRUCTION
from kant4.shared_model.errors import OutputInvalidError
from kant4.shared_model.types import AnswerStatus, ChatMessage

from .context_headers import build_context_items
from .conversation_turns import find_clarification_problem, read_clarification_reply
from .jsonl_source import JsonValue, QaRecord
from .row_exclusions import ExcludedReason
from .settings import SftRunSettings

IGNORE_LABEL_ID = -100
ENABLE_THINKING_TEMPLATE_KEYWORD = "enable_thinking"
CODE_FENCE_PREFIX = "```"
JSON_OBJECT_KEY_START_PATTERN = re.compile(r'^(?:\[\s*)?\{\s*"')
RAG_ANSWER_KEY_PATTERN = re.compile(r'"(?:status|answer|source_ids|reason)"\s*:')
PLAIN_ANSWER_SOURCE_COUNT = 1


class ChatTokenizer(Protocol):
    @property
    def chat_template(self) -> object: ...

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool = ...,
    ) -> object: ...

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]: ...

    def convert_tokens_to_ids(self, tokens: str) -> int | list[int] | None: ...


@dataclass(frozen=True)
class InferencePrompt:
    token_ids: list[int]
    thinking_flag_applied: bool


@dataclass(frozen=True)
class TrainingExample:
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    prompt_length: int


@dataclass(frozen=True)
class PreparedRow:
    row_number: int
    record: QaRecord
    example: TrainingExample


class TemplateAlignmentReport(TypedDict):
    passed: bool
    prompt_matches_inference: bool
    full_render_starts_with_example: bool
    first_mismatch_index: int | None
    prompt_length: int
    example_length: int
    thinking_flag_applied: bool


class GenerationBudget(TypedDict):
    prompt_length: int
    max_new_tokens: int
    skip_reason: str | None


def compute_system_instruction_sha256() -> str:
    return hashlib.sha256(SYSTEM_INSTRUCTION.encode("utf-8")).hexdigest()


def build_prompt_messages(record: QaRecord) -> list[ChatMessage] | ExcludedReason:
    context_items = build_context_items(record)
    if isinstance(context_items, ExcludedReason):
        return context_items
    clarification_problem = find_clarification_problem(record.clarification)
    if clarification_problem is not None:
        return ExcludedReason(
            code="invalid_clarification", detail=clarification_problem
        )
    return build_answer_messages(
        record.question,
        context_items,
        read_clarification_reply(record.clarification),
    )


def require_prompt_messages(record: QaRecord) -> list[ChatMessage]:
    prompt_messages = build_prompt_messages(record)
    if isinstance(prompt_messages, ExcludedReason):
        raise ValueError(
            f"학습 대화를 조립할 수 없는 행이다({prompt_messages.code}: "
            f"{prompt_messages.detail}). 데이터 준비를 통과한 행만 넘긴다."
        )
    return prompt_messages


def list_context_source_ids(record: QaRecord) -> list[str]:
    return extract_source_ids(require_prompt_messages(record)[-1].content)


def build_chat_messages(record: QaRecord, answer: str | None) -> list[ChatMessage]:
    chat_messages = require_prompt_messages(record)
    if answer is not None:
        chat_messages.append(ChatMessage(role="assistant", content=answer))
    return chat_messages


def validate_answer_target(
    answer_json: str, rendered_source_ids: Sequence[str]
) -> str | ExcludedReason:
    try:
        validated_answer = AnswerValidator().validate_model_output(
            answer_json, rendered_source_ids
        )
    except OutputInvalidError as error:
        return ExcludedReason(code="invalid_answer", detail=error.message)
    return json.dumps(validated_answer.model_dump(mode="json"), ensure_ascii=False)


def build_plain_answer_payload(
    answer_text: str, source_id: str
) -> dict[str, JsonValue]:
    return {
        "status": AnswerStatus.ANSWERED.value,
        "answer": answer_text,
        "source_ids": [source_id],
    }


def convert_plain_answer_target(
    record: QaRecord, answer_text: str, rendered_source_ids: Sequence[str]
) -> str | ExcludedReason:
    if not record.context.strip() or not (record.doc_id and record.doc_id.strip()):
        return ExcludedReason(
            code="missing_evidence",
            detail=(
                "평문 정답의 근거를 확인할 수 없다: "
                "context 와 doc_id 가 모두 있어야 한다"
            ),
        )
    if len(rendered_source_ids) != PLAIN_ANSWER_SOURCE_COUNT:
        return ExcludedReason(
            code="missing_evidence",
            detail=(
                f"평문 정답을 붙일 출처가 하나가 아니다: {list(rendered_source_ids)}"
            ),
        )
    plain_answer_payload = build_plain_answer_payload(
        answer_text, rendered_source_ids[0]
    )
    return validate_answer_target(
        json.dumps(plain_answer_payload, ensure_ascii=False), rendered_source_ids
    )


def is_json_container_text(answer_text: str) -> bool:
    try:
        parsed_answer = json.loads(answer_text)
    except json.JSONDecodeError:
        return False
    return isinstance(parsed_answer, dict | list)


def is_json_like_answer(answer_text: str) -> bool:
    return (
        answer_text.startswith(CODE_FENCE_PREFIX)
        or is_json_container_text(answer_text)
        or JSON_OBJECT_KEY_START_PATTERN.match(answer_text) is not None
        or RAG_ANSWER_KEY_PATTERN.search(answer_text) is not None
    )


def build_answer_target(record: QaRecord) -> str | ExcludedReason:
    prompt_messages = build_prompt_messages(record)
    if isinstance(prompt_messages, ExcludedReason):
        return prompt_messages
    rendered_source_ids = extract_source_ids(prompt_messages[-1].content)
    answer_text = record.reference_answer.strip()
    if is_json_like_answer(answer_text):
        return validate_answer_target(answer_text, rendered_source_ids)
    return convert_plain_answer_target(record, answer_text, rendered_source_ids)


def _require_answer_target(record: QaRecord) -> str:
    answer_target = build_answer_target(record)
    if isinstance(answer_target, ExcludedReason):
        raise ValueError(
            f"정답이 RAG 응답 형식이 아니다({answer_target.detail}). "
            "build_answer_target 를 통과한 행만 넘긴다."
        )
    return answer_target


def _build_template_kwargs(
    tokenizer: ChatTokenizer, enable_thinking: bool
) -> dict[str, bool]:
    chat_template = tokenizer.chat_template
    if (
        isinstance(chat_template, str)
        and ENABLE_THINKING_TEMPLATE_KEYWORD in chat_template
    ):
        return {ENABLE_THINKING_TEMPLATE_KEYWORD: enable_thinking}
    return {}


def _render_chat_text(
    tokenizer: ChatTokenizer,
    chat_messages: list[ChatMessage],
    add_generation_prompt: bool,
    template_kwargs: dict[str, bool],
) -> str:
    rendered_text = tokenizer.apply_chat_template(
        [
            {"role": chat_message.role, "content": chat_message.content}
            for chat_message in chat_messages
        ],
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        **template_kwargs,
    )
    if not isinstance(rendered_text, str):
        raise TypeError(
            "apply_chat_template(tokenize=False) 가 문자열이 아닌 "
            f"{type(rendered_text).__name__} 를 돌려줬다. 토크나이저 종류를 확인한다."
        )
    return rendered_text


def render_inference_prompt(
    tokenizer: ChatTokenizer, record: QaRecord, enable_thinking: bool
) -> InferencePrompt:
    template_kwargs = _build_template_kwargs(tokenizer, enable_thinking)
    prompt_text = _render_chat_text(
        tokenizer,
        build_chat_messages(record, None),
        True,
        template_kwargs,
    )
    return InferencePrompt(
        token_ids=tokenizer.encode(prompt_text, add_special_tokens=False),
        thinking_flag_applied=bool(template_kwargs),
    )


def resolve_end_of_turn_id(tokenizer: ChatTokenizer, end_of_turn_token: str) -> int:
    end_of_turn_id = tokenizer.convert_tokens_to_ids(end_of_turn_token)
    if not isinstance(end_of_turn_id, int) or end_of_turn_id == getattr(
        tokenizer, "unk_token_id", None
    ):
        raise ValueError(
            f"종료 토큰 {end_of_turn_token!r} 이 토크나이저 어휘에 없다. "
            "settings.end_of_turn_token 과 토크나이저 ID 를 확인한다."
        )
    return end_of_turn_id


def build_training_example(
    tokenizer: ChatTokenizer, record: QaRecord, settings: SftRunSettings
) -> TrainingExample | ExcludedReason:
    answer_target = build_answer_target(record)
    if isinstance(answer_target, ExcludedReason):
        return answer_target
    prompt = render_inference_prompt(tokenizer, record, settings.enable_thinking)
    completion_ids = [
        *tokenizer.encode(answer_target, add_special_tokens=False),
        resolve_end_of_turn_id(tokenizer, settings.end_of_turn_token),
    ]
    total_length = len(prompt.token_ids) + len(completion_ids)
    if (
        total_length > settings.max_total_tokens
        and not settings.include_over_limit_samples
    ):
        return ExcludedReason(
            code="token_limit",
            detail=f"합산 {total_length} 토큰 > 상한 {settings.max_total_tokens}",
            token_count=total_length,
        )
    return TrainingExample(
        input_ids=prompt.token_ids + completion_ids,
        attention_mask=[1] * total_length,
        labels=[IGNORE_LABEL_ID] * len(prompt.token_ids) + completion_ids,
        prompt_length=len(prompt.token_ids),
    )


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


def _find_first_mismatch_index(
    expected_prefix: list[int], actual_ids: list[int]
) -> int | None:
    for token_index, expected_id in enumerate(expected_prefix):
        if token_index >= len(actual_ids) or actual_ids[token_index] != expected_id:
            return token_index
    return None


def verify_template_alignment(
    tokenizer: ChatTokenizer,
    record: QaRecord,
    example: TrainingExample,
    settings: SftRunSettings,
) -> TemplateAlignmentReport:
    prompt = render_inference_prompt(tokenizer, record, settings.enable_thinking)
    full_text = _render_chat_text(
        tokenizer,
        build_chat_messages(record, _require_answer_target(record)),
        False,
        _build_template_kwargs(tokenizer, settings.enable_thinking),
    )
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    prompt_matches = (
        example.prompt_length == len(prompt.token_ids)
        and example.input_ids[: example.prompt_length] == prompt.token_ids
    )
    first_mismatch_index = _find_first_mismatch_index(example.input_ids, full_ids)
    return TemplateAlignmentReport(
        passed=prompt_matches and first_mismatch_index is None,
        prompt_matches_inference=prompt_matches,
        full_render_starts_with_example=first_mismatch_index is None,
        first_mismatch_index=first_mismatch_index,
        prompt_length=len(prompt.token_ids),
        example_length=len(example.input_ids),
        thinking_flag_applied=prompt.thinking_flag_applied,
    )


def compute_generation_budget(
    prompt_length: int, settings: SftRunSettings
) -> GenerationBudget:
    available_tokens = max(0, settings.max_total_tokens - prompt_length)
    max_new_tokens = min(settings.max_new_tokens, available_tokens)
    skip_reason = None
    if max_new_tokens < settings.min_new_tokens:
        skip_reason = (
            f"출력 예산 {max_new_tokens} 토큰 < 최소 {settings.min_new_tokens} 토큰 "
            f"(입력 {prompt_length} 토큰, 상한 {settings.max_total_tokens})"
        )
    return GenerationBudget(
        prompt_length=prompt_length,
        max_new_tokens=max_new_tokens,
        skip_reason=skip_reason,
    )
