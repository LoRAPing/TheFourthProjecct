import logging
from collections.abc import Iterator
from pathlib import Path

import pytest

from kant4.model_client.factory import create_embedder
from kant4.model_client.token_counting import (
    TokenizerLoadError,
    clear_loaded_token_counters,
)
from kant4.rag.assembly import create_document_chunker, create_retriever
from kant4.shared_model.errors import IndexNotReadyError
from kant4.shared_model.types import IndexManifest, SourceDocument
from kant4.util import ChunkingSettings, Settings
from tests.model_client.token_counting.tokenizer_files import (
    CHARACTER_PRE_TOKENIZER,
    WHITESPACE_PRE_TOKENIZER,
    write_word_level_tokenizer_file,
)
from tests.rag.builders import build_manifest_for_settings, build_test_settings

LARGE_CHUNK_TOKENS = 600
SMALL_EMBEDDER_LIMIT = 32
SMALL_TARGET_TOKENS = 10
SMALL_MAX_TOKENS = 20
TOKENIZER_FILE_NAME = "synthetic-tokenizer.json"
PARAGRAPH_COUNT = 8
WORD_COUNTED_CHUNK_COUNT = 3
EMBEDDER_FALLBACK_COUNTER_NAME = "embedder_fallback"
COUNTER_PARAM_KEY = "token_counter"


@pytest.fixture(autouse=True)
def clear_token_counter_cache() -> Iterator[None]:
    clear_loaded_token_counters()
    yield
    clear_loaded_token_counters()


def write_character_tokenizer(directory: Path) -> Path:
    return write_word_level_tokenizer_file(
        directory / TOKENIZER_FILE_NAME, CHARACTER_PRE_TOKENIZER, []
    )


def build_chunking_settings(tmp_path: Path, tokenizer_file: Path | None) -> Settings:
    return build_test_settings(tmp_path).model_copy(
        update={
            "chunking": ChunkingSettings(
                target_tokens=SMALL_TARGET_TOKENS,
                max_tokens=SMALL_MAX_TOKENS,
                tokenizer_file=tokenizer_file,
            )
        }
    )


def build_three_word_paragraph_document() -> SourceDocument:
    paragraphs = ["aaaa bbbb cccc"] * PARAGRAPH_COUNT
    return SourceDocument(doc_id="doc", source="doc.md", text="\n\n".join(paragraphs))


def test_create_document_chunker_uses_the_configured_max_chunk_tokens() -> None:
    settings = Settings()
    chunker = create_document_chunker(settings, create_embedder(settings))
    assert chunker.max_chunk_tokens == settings.chunking.max_tokens


def test_manifest_records_chunk_settings_and_the_embedder_fallback_counter(
    tmp_path: Path,
) -> None:
    manifest = build_manifest_for_settings(build_chunking_settings(tmp_path, None))
    assert manifest.max_chunk_tokens == SMALL_MAX_TOKENS
    assert manifest.params["chunk_target_tokens"] == SMALL_TARGET_TOKENS
    assert manifest.params["chunk_max_tokens"] == SMALL_MAX_TOKENS
    assert manifest.params[COUNTER_PARAM_KEY] == EMBEDDER_FALLBACK_COUNTER_NAME


def test_manifest_records_the_tokenizer_file_name_when_a_tokenizer_is_set(
    tmp_path: Path,
) -> None:
    tokenizer_file = write_word_level_tokenizer_file(
        tmp_path / TOKENIZER_FILE_NAME, WHITESPACE_PRE_TOKENIZER, []
    )
    settings = build_test_settings(tmp_path).model_copy(
        update={
            "chunking": ChunkingSettings(
                target_tokens=SMALL_EMBEDDER_LIMIT,
                max_tokens=SMALL_EMBEDDER_LIMIT,
                tokenizer_file=tokenizer_file,
            )
        }
    )
    manifest = build_manifest_for_settings(settings)
    assert manifest.params[COUNTER_PARAM_KEY] == TOKENIZER_FILE_NAME


def test_chunker_counts_words_without_a_tokenizer_file(tmp_path: Path) -> None:
    settings = build_chunking_settings(tmp_path, None)
    chunker = create_document_chunker(settings, create_embedder(settings))
    chunks = chunker.split_document(build_three_word_paragraph_document())
    assert len(chunks) == WORD_COUNTED_CHUNK_COUNT


def test_chunker_counts_with_the_tokenizer_file_when_one_is_set(
    tmp_path: Path,
) -> None:
    tokenizer_file = write_character_tokenizer(tmp_path)
    settings = build_chunking_settings(tmp_path, tokenizer_file)
    chunker = create_document_chunker(settings, create_embedder(settings))
    chunks = chunker.split_document(build_three_word_paragraph_document())
    assert len(chunks) == PARAGRAPH_COUNT


def test_create_document_chunker_fails_with_a_named_error_for_a_missing_tokenizer(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    settings = build_chunking_settings(tmp_path, tmp_path / "absent.json")
    with pytest.raises(TokenizerLoadError):
        create_document_chunker(settings, create_embedder(settings))
    assert "action=load_tokenizer" in caplog.text
    assert "error=TokenizerLoadError" in caplog.text


def test_create_retriever_rejects_an_index_whose_chunk_limit_exceeds_the_reranker(
    tmp_path: Path,
) -> None:
    settings = build_test_settings(tmp_path)
    manifest: IndexManifest = build_manifest_for_settings(settings).model_copy(
        update={"max_chunk_tokens": LARGE_CHUNK_TOKENS}
    )
    with pytest.raises(IndexNotReadyError, match="재순위 입력 한도"):
        create_retriever(settings, manifest)
