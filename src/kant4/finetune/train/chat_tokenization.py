from dataclasses import dataclass
from typing import Literal, Protocol, TypedDict

from .jsonl_source import QaRecord
from .prompts import DISCLOSURE_QA_SYSTEM_INSTRUCTION, build_disclosure_qa_user_message
from .settings import SftRunSettings

IGNORE_LABEL_ID = -100
ENABLE_THINKING_TEMPLATE_KEYWORD = "enable_thinking"


class ChatMessage(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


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
class ExcludedReason:
    code: Literal["parse_error", "missing_fields", "empty_answer", "token_limit"]
    detail: str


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


def build_chat_messages(
    context: str, question: str, answer: str | None
) -> list[ChatMessage]:
    chat_messages = [
        ChatMessage(role="system", content=DISCLOSURE_QA_SYSTEM_INSTRUCTION),
        ChatMessage(
            role="user", content=build_disclosure_qa_user_message(context, question)
        ),
    ]
    if answer is not None:
        chat_messages.append(ChatMessage(role="assistant", content=answer))
    return chat_messages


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
            {"role": chat_message["role"], "content": chat_message["content"]}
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
    tokenizer: ChatTokenizer, context: str, question: str, enable_thinking: bool
) -> InferencePrompt:
    template_kwargs = _build_template_kwargs(tokenizer, enable_thinking)
    prompt_text = _render_chat_text(
        tokenizer,
        build_chat_messages(context, question, None),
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
    prompt = render_inference_prompt(
        tokenizer, record.context, record.question, settings.enable_thinking
    )
    answer_ids = tokenizer.encode(record.reference_answer, add_special_tokens=False)
    if not answer_ids:
        return ExcludedReason(code="empty_answer", detail="답변 토큰이 0개")
    completion_ids = [
        *answer_ids,
        resolve_end_of_turn_id(tokenizer, settings.end_of_turn_token),
    ]
    total_length = len(prompt.token_ids) + len(completion_ids)
    if total_length > settings.max_total_tokens:
        return ExcludedReason(
            code="token_limit",
            detail=f"합산 {total_length} 토큰 > 상한 {settings.max_total_tokens}",
        )
    return TrainingExample(
        input_ids=prompt.token_ids + completion_ids,
        attention_mask=[1] * total_length,
        labels=[IGNORE_LABEL_ID] * len(prompt.token_ids) + completion_ids,
        prompt_length=len(prompt.token_ids),
    )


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
    prompt = render_inference_prompt(
        tokenizer, record.context, record.question, settings.enable_thinking
    )
    full_text = _render_chat_text(
        tokenizer,
        build_chat_messages(record.context, record.question, record.reference_answer),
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
