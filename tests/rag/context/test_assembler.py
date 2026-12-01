from kant4.model_client.transports import count_whitespace_tokens
from kant4.rag.context import ContextAssembler, TokenBudget
from kant4.shared_model.types import RetrievedChunk
from tests.rag.builders import build_chunk, build_retrieved_chunks

ALL_CHUNKS_TOKENS = 9
TWO_CHUNKS_TOKENS = 7
CHUNKS = build_retrieved_chunks(
    [
        build_chunk("doc-1#0", "하나 둘 셋"),
        build_chunk("doc-2#0", "넷 다섯 여섯 일곱"),
        build_chunk("doc-3#0", "여덟 아홉"),
    ]
)


def build_assembler(context_token_limit: int) -> ContextAssembler:
    return ContextAssembler(
        TokenBudget(max_input_tokens=context_token_limit + 1, reserved_output_tokens=1),
        count_whitespace_tokens,
    )


def test_assemble_context_gives_consecutive_source_ids_in_retrieval_order() -> None:
    assembled = build_assembler(100).assemble_context(CHUNKS)
    assert [item.source_id for item in assembled.items] == ["S1", "S2", "S3"]
    assert [item.chunk.chunk_id for item in assembled.items] == [
        "doc-1#0",
        "doc-2#0",
        "doc-3#0",
    ]
    assert assembled.dropped_chunk_ids == []
    assert assembled.token_count == ALL_CHUNKS_TOKENS


def test_assemble_context_drops_chunks_that_exceed_the_budget() -> None:
    assembled = build_assembler(8).assemble_context(CHUNKS)
    assert [item.chunk.chunk_id for item in assembled.items] == ["doc-1#0", "doc-2#0"]
    assert assembled.dropped_chunk_ids == ["doc-3#0"]
    assert assembled.token_count == TWO_CHUNKS_TOKENS


def test_assemble_context_drops_every_chunk_after_the_first_that_does_not_fit() -> None:
    assembled = build_assembler(5).assemble_context(CHUNKS)
    assert [item.source_id for item in assembled.items] == ["S1"]
    assert assembled.dropped_chunk_ids == ["doc-2#0", "doc-3#0"]


def test_assemble_context_numbers_only_the_kept_chunks() -> None:
    assembled = build_assembler(7).assemble_context(CHUNKS)
    assert [item.source_id for item in assembled.items] == ["S1", "S2"]


def test_assemble_context_keeps_nothing_when_first_chunk_exceeds_budget() -> None:
    assembled = build_assembler(2).assemble_context(CHUNKS)
    assert assembled.items == []
    assert assembled.dropped_chunk_ids == ["doc-1#0", "doc-2#0", "doc-3#0"]
    assert assembled.token_count == 0


def test_assemble_context_accepts_empty_retrieval_result() -> None:
    assembled = build_assembler(100).assemble_context([])
    assert assembled.items == []
    assert assembled.dropped_chunk_ids == []
    assert assembled.token_count == 0


def test_assemble_context_follows_rank_order_not_input_order() -> None:
    reversed_chunks: list[RetrievedChunk] = list(reversed(CHUNKS))
    assembled = build_assembler(100).assemble_context(reversed_chunks)
    assert [item.chunk.chunk_id for item in assembled.items] == [
        "doc-1#0",
        "doc-2#0",
        "doc-3#0",
    ]


def test_assemble_context_keeps_chunk_objects_unchanged() -> None:
    assembled = build_assembler(100).assemble_context(CHUNKS)
    assert [item.chunk for item in assembled.items] == [
        retrieved.chunk for retrieved in CHUNKS
    ]


def test_assemble_context_uses_input_limit_minus_reserved_output() -> None:
    assembler = ContextAssembler(
        TokenBudget(max_input_tokens=10, reserved_output_tokens=5),
        count_whitespace_tokens,
    )
    assembled = assembler.assemble_context(CHUNKS)
    assert [item.chunk.chunk_id for item in assembled.items] == ["doc-1#0"]
