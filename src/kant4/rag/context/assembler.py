from collections.abc import Callable, Sequence
from dataclasses import dataclass

from kant4.rag.context.budget import TokenBudget
from kant4.shared_model.types import ContextItem, RetrievedChunk

SOURCE_ID_PREFIX = "S"


@dataclass(frozen=True)
class AssembledContext:
    items: list[ContextItem]
    dropped_chunk_ids: list[str]
    token_count: int


class ContextAssembler:
    def __init__(self, budget: TokenBudget, count_tokens: Callable[[str], int]) -> None:
        self._budget = budget
        self._count_tokens = count_tokens

    def assemble_context(self, chunks: Sequence[RetrievedChunk]) -> AssembledContext:
        ordered_chunks = sorted(chunks, key=lambda retrieved: retrieved.rank)
        items: list[ContextItem] = []
        used_tokens = 0
        for retrieved_chunk in ordered_chunks:
            chunk_tokens = self._count_tokens(retrieved_chunk.chunk.text)
            if used_tokens + chunk_tokens > self._budget.context_token_limit:
                break
            items.append(
                ContextItem(
                    source_id=f"{SOURCE_ID_PREFIX}{len(items) + 1}",
                    chunk=retrieved_chunk.chunk,
                )
            )
            used_tokens += chunk_tokens
        return AssembledContext(
            items=items,
            dropped_chunk_ids=[
                retrieved.chunk.chunk_id for retrieved in ordered_chunks[len(items) :]
            ],
            token_count=used_tokens,
        )
