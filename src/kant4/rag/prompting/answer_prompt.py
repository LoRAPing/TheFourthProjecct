import hashlib
import json
import re
from collections.abc import Sequence

from kant4.rag.prompting.instructions import (
    COMPANY_NAME_CLARIFICATION_MESSAGE,
    CONTEXT_TAG,
    QUESTION_TAG,
    SYSTEM_INSTRUCTION,
)
from kant4.shared_model.types import ChatMessage, ContextItem, ModelInput

PROMPT_VERSION = "v3"

SECTION_TAG_PATTERN = re.compile(rf"\[/?\s*(?:{QUESTION_TAG}|{CONTEXT_TAG})\s*\]")
CONTEXT_SECTION_PATTERN = re.compile(
    rf"\[{CONTEXT_TAG}\]\n(.*)\n\[/{CONTEXT_TAG}\]", re.DOTALL
)
SOURCE_HEADER_PATTERN = re.compile(r"^\[(S\d+)\] ", re.MULTILINE)
FULLWIDTH_LEFT_BRACKET = chr(0xFF3B)
FULLWIDTH_RIGHT_BRACKET = chr(0xFF3D)
FULLWIDTH_BRACKETS = str.maketrans(
    {"[": FULLWIDTH_LEFT_BRACKET, "]": FULLWIDTH_RIGHT_BRACKET}
)


def neutralize_section_tags(text: str) -> str:
    return SECTION_TAG_PATTERN.sub(
        lambda match: match.group(0).translate(FULLWIDTH_BRACKETS), text
    )


def format_page_label(pages: Sequence[int]) -> str:
    first_page, last_page = min(pages), max(pages)
    if first_page == last_page:
        return f"p.{first_page}"
    return f"p.{first_page}-{last_page}"


def format_source_header(item: ContextItem) -> str:
    header_parts = [f"[{item.source_id}]", neutralize_section_tags(item.chunk.source)]
    if item.chunk.title:
        header_parts.append(neutralize_section_tags(item.chunk.title))
    if item.chunk.pages:
        header_parts.append(format_page_label(item.chunk.pages))
    return " ".join(header_parts)


def render_context_block(item: ContextItem) -> str:
    chunk_text = neutralize_section_tags(item.chunk.text.strip())
    return f"{format_source_header(item)}\n{chunk_text}"


def render_question_block(question: str) -> str:
    question_text = neutralize_section_tags(question.strip())
    return f"[{QUESTION_TAG}]\n{question_text}\n[/{QUESTION_TAG}]"


def render_user_prompt(question: str, context_items: Sequence[ContextItem]) -> str:
    context_text = "\n\n".join(render_context_block(item) for item in context_items)
    return (
        f"{render_question_block(question)}\n\n"
        f"[{CONTEXT_TAG}]\n{context_text}\n[/{CONTEXT_TAG}]"
    )


def build_answer_messages(
    question: str,
    context_items: Sequence[ContextItem],
    clarification_reply: str | None = None,
) -> list[ChatMessage]:
    system_message = ChatMessage(role="system", content=SYSTEM_INSTRUCTION)
    if clarification_reply is None:
        return [
            system_message,
            ChatMessage(
                role="user", content=render_user_prompt(question, context_items)
            ),
        ]
    return [
        system_message,
        ChatMessage(role="user", content=render_question_block(question)),
        ChatMessage(role="assistant", content=COMPANY_NAME_CLARIFICATION_MESSAGE),
        ChatMessage(
            role="user",
            content=render_user_prompt(clarification_reply, context_items),
        ),
    ]


def calculate_input_hash(messages: Sequence[ChatMessage]) -> str:
    payload = json.dumps(
        [[message.role, message.content] for message in messages], ensure_ascii=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def extract_source_ids(prompt_text: str) -> list[str]:
    context_section = CONTEXT_SECTION_PATTERN.search(prompt_text)
    if context_section is None:
        return []
    return SOURCE_HEADER_PATTERN.findall(context_section.group(1))


class AnswerPromptTemplate:
    def build_model_input(
        self,
        question: str,
        context_items: Sequence[ContextItem],
        clarification_reply: str | None = None,
    ) -> ModelInput:
        messages = build_answer_messages(question, context_items, clarification_reply)
        return self.build_model_input_from_messages(messages, context_items)

    def build_model_input_from_messages(
        self,
        messages: Sequence[ChatMessage],
        context_items: Sequence[ContextItem],
        token_count: int | None = None,
    ) -> ModelInput:
        return ModelInput(
            messages=list(messages),
            chunks_used=[item.chunk.chunk_id for item in context_items],
            prompt_version=PROMPT_VERSION,
            token_count=token_count,
            input_hash=calculate_input_hash(messages),
        )
