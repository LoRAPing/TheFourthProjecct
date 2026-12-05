import pytest

from kant4.model_client.transports import count_whitespace_tokens
from kant4.rag.indexing import DocumentChunker, EmbeddingTokenLimit
from kant4.shared_model.errors import IngestError
from kant4.shared_model.types import SourceDocument

CHUNK_LIMIT = 100
EMBEDDING_LIMIT = 6
PARAGRAPH = "가 나 다 라"
PARAGRAPH_COUNT = 4
DOUBLE_COUNT_FACTOR = 2


def count_doubled_word_tokens(text: str) -> int:
    return count_whitespace_tokens(text) * DOUBLE_COUNT_FACTOR


def build_document(text: str) -> SourceDocument:
    return SourceDocument(doc_id="doc", source="doc.md", text=text)


def build_chunker(embedding_limit: EmbeddingTokenLimit | None) -> DocumentChunker:
    return DocumentChunker(
        count_whitespace_tokens, CHUNK_LIMIT, CHUNK_LIMIT, embedding_limit
    )


def test_chunker_splits_text_that_exceeds_only_the_embedding_limit() -> None:
    text = "\n\n".join([PARAGRAPH] * PARAGRAPH_COUNT)
    limit = EmbeddingTokenLimit(count_doubled_word_tokens, EMBEDDING_LIMIT * 2)
    chunks = build_chunker(limit).split_document(build_document(text))
    assert len(chunks) == PARAGRAPH_COUNT
    assert all(
        count_doubled_word_tokens(chunk.text) <= limit.max_tokens for chunk in chunks
    )


def test_chunker_does_not_split_when_both_limits_are_met() -> None:
    text = "\n\n".join([PARAGRAPH] * 2)
    limit = EmbeddingTokenLimit(count_whitespace_tokens, CHUNK_LIMIT)
    chunks = build_chunker(limit).split_document(build_document(text))
    assert len(chunks) == 1


def test_chunker_names_the_embedding_limit_when_one_sentence_exceeds_it() -> None:
    limit = EmbeddingTokenLimit(count_whitespace_tokens, 2)
    with pytest.raises(IngestError, match="임베더 기준"):
        build_chunker(limit).split_document(build_document(PARAGRAPH))


def test_chunker_names_the_chunk_limit_when_one_sentence_exceeds_it() -> None:
    chunker = DocumentChunker(count_whitespace_tokens, 2)
    with pytest.raises(IngestError, match="청크 기준"):
        chunker.split_document(build_document(PARAGRAPH))
