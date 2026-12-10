import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from kant4.finetune.evaluate.judge_prompt_text import (
    JUDGE_PROMPT_VERSION,
    JUDGE_SYSTEM_PROMPT_TEMPLATE,
    JUDGE_USER_PROMPT_TEMPLATE,
    NO_CLARIFICATION_REPLY_TEXT,
)
from kant4.shared_model.errors import InvalidInputError
from kant4.shared_model.types import ChatMessage, ModelInput

REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_METRICS_DOCUMENT_PATH = (
    REPOSITORY_ROOT / "data" / "finetune" / "evaluate" / "evaluation_metrics.md"
)


@dataclass(frozen=True)
class AnswerToJudge:
    record_id: str
    question: str
    clarification_reply: str | None
    passage: str
    reference_answer: str
    model_answer: str


def read_metrics_document(path: Path = DEFAULT_METRICS_DOCUMENT_PATH) -> str:
    metrics_document = path.read_text(encoding="utf-8")
    if not metrics_document.strip():
        raise InvalidInputError(f"채점 지표 문서 내용이 비어 있다: {path}")
    return metrics_document


def render_judge_system_prompt(metrics_document: str) -> str:
    return JUDGE_SYSTEM_PROMPT_TEMPLATE.substitute(
        metrics_document=metrics_document.strip(),
        no_clarification_reply_text=NO_CLARIFICATION_REPLY_TEXT,
    )


def render_judge_user_prompt(answer: AnswerToJudge) -> str:
    return JUDGE_USER_PROMPT_TEMPLATE.substitute(
        question=answer.question,
        clarification_reply=(
            NO_CLARIFICATION_REPLY_TEXT
            if answer.clarification_reply is None
            else answer.clarification_reply
        ),
        passage=answer.passage,
        reference_answer=answer.reference_answer,
        model_answer=answer.model_answer,
    )


def build_judge_messages(
    answer: AnswerToJudge, metrics_document: str
) -> list[ChatMessage]:
    return [
        ChatMessage(
            role="system", content=render_judge_system_prompt(metrics_document)
        ),
        ChatMessage(role="user", content=render_judge_user_prompt(answer)),
    ]


def calculate_messages_hash(messages: Sequence[ChatMessage]) -> str:
    payload = json.dumps(
        [[message.role, message.content] for message in messages], ensure_ascii=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_judge_model_input(answer: AnswerToJudge, metrics_document: str) -> ModelInput:
    if not metrics_document.strip():
        raise InvalidInputError("채점 지표 문서 내용이 비어 있다")
    messages = build_judge_messages(answer, metrics_document)
    return ModelInput(
        messages=messages,
        chunks_used=[],
        prompt_version=JUDGE_PROMPT_VERSION,
        token_count=None,
        input_hash=calculate_messages_hash(messages),
    )
