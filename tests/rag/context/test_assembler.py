from collections.abc import Sequence

import pytest

from kant4.model_client.transports import count_whitespace_tokens
from kant4.rag.context import AnswerMessagesBuilder, ContextAssembler, TokenBudget
from kant4.rag.prompting import (
    build_answer_messages,
    build_rendered_prompt_token_counter,
    render_chat_template,
)
from kant4.shared_model.errors import InvalidInputError
from kant4.shared_model.types import ChatMessage, ContextItem, RetrievedChunk
from tests.rag.builders import (
    build_chunk,
    build_retrieved_chunks,
    count_chunk_body_words,
)

ALL_CHUNKS_TOKENS = 9
TWO_CHUNKS_TOKENS = 7
QUESTION = "질문"
LONG_QUESTION = "아주 긴 질문 " * 30
CLARIFICATION_REPLY = "가나전자요"
CLARIFIED_MESSAGE_COUNT = 4
CHUNKS = build_retrieved_chunks(
    [
        build_chunk("doc-1#0", "하나 둘 셋"),
        build_chunk("doc-2#0", "넷 다섯 여섯 일곱"),
        build_chunk("doc-3#0", "여덟 아홉"),
    ]
)
ALL_ITEMS = [
    ContextItem(source_id=f"S{position}", chunk=retrieved.chunk)
    for position, retrieved in enumerate(CHUNKS, start=1)
]


def build_messages_for(
    question: str, clarification_reply: str | None = None
) -> AnswerMessagesBuilder:
    def build_messages(context_items: Sequence[ContextItem]) -> list[ChatMessage]:
        return build_answer_messages(question, context_items, clarification_reply)

    return build_messages


def build_assembler(context_token_limit: int) -> ContextAssembler:
    return ContextAssembler(
        TokenBudget(max_input_tokens=context_token_limit + 1, reserved_output_tokens=1),
        count_chunk_body_words,
    )


def build_prompt_assembler(max_input: int, reserved_output: int) -> ContextAssembler:
    return ContextAssembler(
        TokenBudget(max_input_tokens=max_input, reserved_output_tokens=reserved_output),
        build_rendered_prompt_token_counter(count_whitespace_tokens),
    )


def count_full_prompt_tokens(
    question: str, items: list[ContextItem], clarification_reply: str | None = None
) -> int:
    return count_whitespace_tokens(
        render_chat_template(
            build_answer_messages(question, items, clarification_reply)
        )
    )


def test_assemble_context_gives_consecutive_source_ids_in_retrieval_order() -> None:
    assembled = build_assembler(100).assemble_context(
        build_messages_for(QUESTION), CHUNKS
    )
    assert [item.source_id for item in assembled.items] == ["S1", "S2", "S3"]
    assert [item.chunk.chunk_id for item in assembled.items] == [
        "doc-1#0",
        "doc-2#0",
        "doc-3#0",
    ]
    assert assembled.dropped_chunk_ids == []
    assert assembled.token_count == ALL_CHUNKS_TOKENS


def test_assemble_context_drops_chunks_that_exceed_the_budget() -> None:
    assembled = build_assembler(8).assemble_context(
        build_messages_for(QUESTION), CHUNKS
    )
    assert [item.chunk.chunk_id for item in assembled.items] == ["doc-1#0", "doc-2#0"]
    assert assembled.dropped_chunk_ids == ["doc-3#0"]
    assert assembled.token_count == TWO_CHUNKS_TOKENS


def test_assemble_context_keeps_chunks_when_total_equals_the_limit_exactly() -> None:
    assembled = build_assembler(ALL_CHUNKS_TOKENS).assemble_context(
        build_messages_for(QUESTION), CHUNKS
    )
    assert len(assembled.items) == len(CHUNKS)


def test_assemble_context_drops_a_chunk_when_total_is_one_over_the_limit() -> None:
    assembled = build_assembler(ALL_CHUNKS_TOKENS - 1).assemble_context(
        build_messages_for(QUESTION), CHUNKS
    )
    assert len(assembled.items) == len(CHUNKS) - 1


def test_assemble_context_drops_every_chunk_after_the_first_that_does_not_fit() -> None:
    assembled = build_assembler(5).assemble_context(
        build_messages_for(QUESTION), CHUNKS
    )
    assert [item.source_id for item in assembled.items] == ["S1"]
    assert assembled.dropped_chunk_ids == ["doc-2#0", "doc-3#0"]


def test_assemble_context_keeps_nothing_when_first_chunk_exceeds_budget() -> None:
    assembled = build_assembler(2).assemble_context(
        build_messages_for(QUESTION), CHUNKS
    )
    assert assembled.items == []
    assert assembled.dropped_chunk_ids == ["doc-1#0", "doc-2#0", "doc-3#0"]


def test_assemble_context_accepts_empty_retrieval_result() -> None:
    assembled = build_assembler(100).assemble_context(build_messages_for(QUESTION), [])
    assert assembled.items == []
    assert assembled.dropped_chunk_ids == []


def test_assemble_context_follows_rank_order_not_input_order() -> None:
    reversed_chunks: list[RetrievedChunk] = list(reversed(CHUNKS))
    assembled = build_assembler(100).assemble_context(
        build_messages_for(QUESTION), reversed_chunks
    )
    assert [item.chunk.chunk_id for item in assembled.items] == [
        "doc-1#0",
        "doc-2#0",
        "doc-3#0",
    ]


def test_assemble_context_keeps_chunk_objects_unchanged() -> None:
    assembled = build_assembler(100).assemble_context(
        build_messages_for(QUESTION), CHUNKS
    )
    assert [item.chunk for item in assembled.items] == [
        retrieved.chunk for retrieved in CHUNKS
    ]


def test_assemble_context_uses_input_limit_minus_reserved_output() -> None:
    first_chunk_prompt_tokens = count_full_prompt_tokens(
        QUESTION, [ContextItem(source_id="S1", chunk=CHUNKS[0].chunk)]
    )
    assembler = build_prompt_assembler(first_chunk_prompt_tokens + 5, 5)
    assembled = assembler.assemble_context(build_messages_for(QUESTION), CHUNKS)
    assert [item.chunk.chunk_id for item in assembled.items] == ["doc-1#0"]


def test_assemble_context_counts_the_whole_rendered_prompt_as_token_count() -> None:
    assembled = build_prompt_assembler(10000, 1).assemble_context(
        build_messages_for(QUESTION), CHUNKS
    )
    assert assembled.token_count == count_full_prompt_tokens(QUESTION, assembled.items)


def test_assemble_context_fits_when_rendered_prompt_equals_the_limit() -> None:
    all_items_tokens = (
        build_prompt_assembler(10000, 1)
        .assemble_context(build_messages_for(QUESTION), CHUNKS)
        .token_count
    )
    exact = build_prompt_assembler(all_items_tokens + 1, 1)
    assert len(
        exact.assemble_context(build_messages_for(QUESTION), CHUNKS).items
    ) == len(CHUNKS)
    one_short = build_prompt_assembler(all_items_tokens, 1)
    assert (
        len(one_short.assemble_context(build_messages_for(QUESTION), CHUNKS).items)
        == len(CHUNKS) - 1
    )


def test_assemble_context_keeps_fewer_chunks_when_question_overhead_is_larger() -> None:
    one_long_chunk_limit = count_full_prompt_tokens(LONG_QUESTION, ALL_ITEMS[:1]) + 1
    short_question_count = len(
        build_prompt_assembler(one_long_chunk_limit, 1)
        .assemble_context(build_messages_for(QUESTION), CHUNKS)
        .items
    )
    long_question_count = len(
        build_prompt_assembler(one_long_chunk_limit, 1)
        .assemble_context(build_messages_for(LONG_QUESTION), CHUNKS)
        .items
    )
    assert long_question_count < short_question_count


def test_assemble_context_raises_invalid_input_when_question_alone_exceeds_limit() -> (
    None
):
    question_only_tokens = count_full_prompt_tokens(QUESTION, [])
    assembler = build_prompt_assembler(question_only_tokens, 1)
    with pytest.raises(InvalidInputError, match="CONTEXT_MAX_INPUT_TOKENS"):
        assembler.assemble_context(build_messages_for(QUESTION), CHUNKS)


def test_assemble_context_returns_the_messages_it_counted() -> None:
    assembled = build_prompt_assembler(10000, 1).assemble_context(
        build_messages_for(QUESTION, CLARIFICATION_REPLY), CHUNKS
    )
    assert assembled.messages == build_answer_messages(
        QUESTION, assembled.items, CLARIFICATION_REPLY
    )
    assert len(assembled.messages) == CLARIFIED_MESSAGE_COUNT


def test_assemble_context_counts_every_turn_after_a_clarification() -> None:
    assembled = build_prompt_assembler(10000, 1).assemble_context(
        build_messages_for(QUESTION, CLARIFICATION_REPLY), CHUNKS
    )
    assert assembled.token_count == count_full_prompt_tokens(
        QUESTION, assembled.items, CLARIFICATION_REPLY
    )
    assert assembled.token_count > count_full_prompt_tokens(
        CLARIFICATION_REPLY, assembled.items
    )


def test_assemble_context_keeps_fewer_chunks_when_the_pending_question_is_long() -> (
    None
):
    one_long_chunk_limit = (
        count_full_prompt_tokens(LONG_QUESTION, ALL_ITEMS[:1], CLARIFICATION_REPLY) + 1
    )
    short_pending_count = len(
        build_prompt_assembler(one_long_chunk_limit, 1)
        .assemble_context(build_messages_for(QUESTION, CLARIFICATION_REPLY), CHUNKS)
        .items
    )
    long_pending_count = len(
        build_prompt_assembler(one_long_chunk_limit, 1)
        .assemble_context(
            build_messages_for(LONG_QUESTION, CLARIFICATION_REPLY), CHUNKS
        )
        .items
    )
    assert long_pending_count < short_pending_count


def test_assemble_context_raises_invalid_input_when_clarified_turns_exceed_limit() -> (
    None
):
    turns_only_tokens = count_full_prompt_tokens(LONG_QUESTION, [], CLARIFICATION_REPLY)
    assembler = build_prompt_assembler(turns_only_tokens, 1)
    with pytest.raises(InvalidInputError, match="CONTEXT_MAX_INPUT_TOKENS"):
        assembler.assemble_context(
            build_messages_for(LONG_QUESTION, CLARIFICATION_REPLY), CHUNKS
        )
