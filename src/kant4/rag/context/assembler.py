from collections.abc import Callable, Sequence
from dataclasses import dataclass

from kant4.rag.context.budget import TokenBudget
from kant4.shared_model.errors import InvalidInputError
from kant4.shared_model.types import ChatMessage, ContextItem, RetrievedChunk

SOURCE_ID_PREFIX = "S"

type AnswerMessagesBuilder = Callable[[Sequence[ContextItem]], list[ChatMessage]]
type PromptTokenCounter = Callable[[Sequence[ChatMessage]], int]


@dataclass(frozen=True)
class AssembledContext:
    items: list[ContextItem]
    dropped_chunk_ids: list[str]
    token_count: int
    messages: list[ChatMessage]


class ContextAssembler:
    def __init__(
        self, budget: TokenBudget, count_prompt_tokens: PromptTokenCounter
    ) -> None:
        self._budget = budget
        self._count_prompt_tokens = count_prompt_tokens

    def assemble_context(
        self, build_messages: AnswerMessagesBuilder, chunks: Sequence[RetrievedChunk]
    ) -> AssembledContext:
        ordered_chunks = sorted(chunks, key=lambda retrieved: retrieved.rank)
        items: list[ContextItem] = []
        messages = build_messages(items)
        used_tokens = self._count_prompt_tokens(messages)
        self._check_prompt_without_context_fits(used_tokens)
        for retrieved_chunk in ordered_chunks:
            candidate_items = [
                *items,
                ContextItem(
                    source_id=f"{SOURCE_ID_PREFIX}{len(items) + 1}",
                    chunk=retrieved_chunk.chunk,
                ),
            ]
            candidate_messages = build_messages(candidate_items)
            candidate_tokens = self._count_prompt_tokens(candidate_messages)
            if candidate_tokens > self._budget.context_token_limit:
                break
            items, messages, used_tokens = (
                candidate_items,
                candidate_messages,
                candidate_tokens,
            )
        return AssembledContext(
            items=items,
            dropped_chunk_ids=[
                retrieved.chunk.chunk_id for retrieved in ordered_chunks[len(items) :]
            ],
            token_count=used_tokens,
            messages=messages,
        )

    def _check_prompt_without_context_fits(self, prompt_tokens: int) -> None:
        if prompt_tokens <= self._budget.context_token_limit:
            return
        raise InvalidInputError(
            "질문과 프롬프트만으로 토큰 한도"
            f"({self._budget.context_token_limit})를 넘는다({prompt_tokens} 토큰). "
            "질문을 줄이거나 CONTEXT_MAX_INPUT_TOKENS 설정을 확인한다"
        )
