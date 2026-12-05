import logging
from collections.abc import Iterator
from pathlib import Path

import pytest

from kant4.model_client.factory import create_embedder
from kant4.model_client.token_counting import (
    TokenizerLoadError,
    clear_loaded_token_counters,
)
from kant4.rag.assembly import (
    create_document_chunker,
    create_indexer,
    create_retriever,
    pick_chunk_max_tokens,
    pick_chunk_target_tokens,
)
from kant4.shared_model.types import (
    IndexBuildRequest,
    RequestContext,
    RetrievalMode,
    RetrievalRequest,
    SourceDocument,
)
from kant4.util import ChunkingSettings, EmbeddingSettings, RerankSettings, Settings
from tests.model_client.token_counting.tokenizer_files import (
    CHARACTER_PRE_TOKENIZER,
    WHITESPACE_PRE_TOKENIZER,
    write_special_token_tokenizer_file,
    write_word_level_tokenizer_file,
)
from tests.rag.builders import build_manifest_for_settings, build_test_settings

RERANK_LIMIT_BELOW_CHUNK_LIMIT = 512

LARGE_CHUNK_TOKENS = 600
LARGE_TARGET_TOKENS = 500
LONG_LINE_WORD_COUNT = 100
LONG_LINE_EMBEDDER_LIMIT = 256
LONG_LINE_MIN_CHUNK_COUNT = 2
SMALL_EMBEDDER_LIMIT = 32
SMALL_TARGET_TOKENS = 10
TWO_WORD_EMBEDDER_LIMIT = 3
SPECIAL_EMBEDDER_LIMIT = 5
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
    counter_name = str(manifest.params[COUNTER_PARAM_KEY])
    assert counter_name.startswith(f"{TOKENIZER_FILE_NAME}@")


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


def build_settings_with_limits(
    tmp_path: Path, embedder_limit: int, chunk_target: int, chunk_max: int
) -> Settings:
    base_settings = build_test_settings(tmp_path)
    return base_settings.model_copy(
        update={
            "embedding": EmbeddingSettings(max_input_tokens=embedder_limit),
            "chunking": ChunkingSettings(
                target_tokens=chunk_target, max_tokens=chunk_max
            ),
        }
    )


def write_long_line_document(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    long_line = " ".join(["word"] * LONG_LINE_WORD_COUNT)
    (directory / "long.md").write_text("\n".join([long_line] * 3), encoding="utf-8")
    return directory


def test_chunker_limit_shrinks_to_the_embedder_limit(tmp_path: Path) -> None:
    settings = build_settings_with_limits(
        tmp_path, SMALL_EMBEDDER_LIMIT, LARGE_TARGET_TOKENS, LARGE_CHUNK_TOKENS
    )
    chunker = create_document_chunker(settings, create_embedder(settings))
    assert chunker.max_chunk_tokens == SMALL_EMBEDDER_LIMIT


def test_chunker_uses_the_configured_limit_when_the_embedder_limit_is_larger(
    tmp_path: Path,
) -> None:
    settings = build_settings_with_limits(
        tmp_path, LARGE_CHUNK_TOKENS * 2, SMALL_TARGET_TOKENS, SMALL_MAX_TOKENS
    )
    manifest = build_manifest_for_settings(settings)
    assert manifest.max_chunk_tokens == SMALL_MAX_TOKENS
    assert manifest.params["chunk_target_tokens"] == SMALL_TARGET_TOKENS
    assert manifest.params["chunk_max_tokens"] == SMALL_MAX_TOKENS


def test_effective_target_never_exceeds_the_effective_limit(tmp_path: Path) -> None:
    settings = build_settings_with_limits(
        tmp_path, SMALL_EMBEDDER_LIMIT, LARGE_CHUNK_TOKENS, LARGE_CHUNK_TOKENS
    )
    embedder = create_embedder(settings)
    assert pick_chunk_target_tokens(settings.chunking, embedder) == SMALL_EMBEDDER_LIMIT


def test_manifest_records_the_effective_limits_and_a_large_document_is_indexed(
    tmp_path: Path,
) -> None:
    settings = build_settings_with_limits(
        tmp_path, LONG_LINE_EMBEDDER_LIMIT, LARGE_TARGET_TOKENS, LARGE_CHUNK_TOKENS
    )
    documents_directory = write_long_line_document(tmp_path / "long-documents")
    manifest = create_indexer(settings).build_index(
        IndexBuildRequest(
            documents_dir=documents_directory, index_name=settings.index.name
        )
    )
    assert manifest.max_chunk_tokens == LONG_LINE_EMBEDDER_LIMIT
    assert manifest.params["chunk_max_tokens"] == LONG_LINE_EMBEDDER_LIMIT
    assert manifest.params["chunk_target_tokens"] == LONG_LINE_EMBEDDER_LIMIT
    assert manifest.chunk_count >= LONG_LINE_MIN_CHUNK_COUNT


def test_reranker_check_uses_the_effective_chunk_limit(tmp_path: Path) -> None:
    settings = build_settings_with_limits(
        tmp_path, SMALL_EMBEDDER_LIMIT, LARGE_TARGET_TOKENS, LARGE_CHUNK_TOKENS
    )
    effective_limit = pick_chunk_max_tokens(
        settings.chunking, create_embedder(settings)
    )
    manifest = build_manifest_for_settings(settings)
    assert manifest.max_chunk_tokens == effective_limit
    assert (
        create_retriever(settings, manifest).index.max_chunk_tokens == effective_limit
    )


def test_chunker_with_a_tokenizer_file_also_respects_the_embedder_limit(
    tmp_path: Path,
) -> None:
    settings = build_test_settings(tmp_path).model_copy(
        update={
            "embedding": EmbeddingSettings(
                max_input_tokens=TWO_WORD_EMBEDDER_LIMIT, document_prefix=""
            ),
            "chunking": ChunkingSettings(
                target_tokens=LARGE_TARGET_TOKENS,
                max_tokens=LARGE_CHUNK_TOKENS,
                tokenizer_file=write_character_tokenizer(tmp_path),
            ),
        }
    )
    embedder = create_embedder(settings)
    chunks = create_document_chunker(settings, embedder).split_document(
        build_three_word_paragraph_document()
    )
    assert len(chunks) == PARAGRAPH_COUNT
    assert all(
        embedder.count_tokens(chunk.text) <= TWO_WORD_EMBEDDER_LIMIT for chunk in chunks
    )


@pytest.mark.parametrize("mode", [RetrievalMode.NAIVE, RetrievalMode.HYBRID])
async def test_create_retriever_serves_non_rerank_modes_with_a_small_reranker(
    tmp_path: Path, mode: RetrievalMode
) -> None:
    settings = build_test_settings(tmp_path).model_copy(
        update={
            "rerank": RerankSettings(max_input_tokens=RERANK_LIMIT_BELOW_CHUNK_LIMIT)
        }
    )
    manifest = build_manifest_for_settings(settings).model_copy(
        update={"max_chunk_tokens": LARGE_CHUNK_TOKENS}
    )
    retriever = create_retriever(settings, manifest)
    result = await retriever.retrieve_chunks(
        RetrievalRequest(query="소각 예정일", mode=mode, k=2),
        RequestContext(request_id="request-1"),
    )
    assert result.chunks


def test_chunker_cuts_finer_when_the_embedder_tokenizer_adds_special_tokens(
    tmp_path: Path,
) -> None:
    chunk_tokenizer_file = write_word_level_tokenizer_file(
        tmp_path / TOKENIZER_FILE_NAME, WHITESPACE_PRE_TOKENIZER, ["a", "b"]
    )
    embedding_tokenizer_file = write_special_token_tokenizer_file(
        tmp_path / "embedding-special.json", ["a", "b"]
    )
    settings = build_test_settings(tmp_path).model_copy(
        update={
            "embedding": EmbeddingSettings(
                max_input_tokens=SPECIAL_EMBEDDER_LIMIT,
                document_prefix="",
                tokenizer_file=embedding_tokenizer_file,
            ),
            "chunking": ChunkingSettings(
                target_tokens=LARGE_TARGET_TOKENS,
                max_tokens=LARGE_CHUNK_TOKENS,
                tokenizer_file=chunk_tokenizer_file,
            ),
        }
    )
    embedder = create_embedder(settings)
    chunks = create_document_chunker(settings, embedder).split_document(
        SourceDocument(
            doc_id="doc",
            source="doc.md",
            text="\n\n".join(["a b"] * PARAGRAPH_COUNT),
        )
    )
    assert len(chunks) == PARAGRAPH_COUNT
    assert all(
        embedder.count_tokens(chunk.text) <= SPECIAL_EMBEDDER_LIMIT for chunk in chunks
    )
