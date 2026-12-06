from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from kant4.model_client.token_counting import clear_loaded_token_counters
from kant4.model_client.transports import count_whitespace_tokens
from kant4.rag.assembly import select_rerank_token_counter
from kant4.rag.retrieval import RerankStep
from kant4.shared_model.errors import RetrievalError
from kant4.util import ChunkingSettings, EmbeddingSettings, Settings
from tests.model_client.builders import build_reranker
from tests.model_client.token_counting.tokenizer_files import (
    WHITESPACE_PRE_TOKENIZER,
    write_special_token_tokenizer_file,
    write_word_level_tokenizer_file,
)
from tests.rag.builders import build_chunk, build_retrieved_chunks, build_test_settings

RERANK_LIMIT = 512
QUERY_TOKEN_COUNT = 100
FITTING_CHUNK_TOKEN_COUNT = 411
OVERFLOWING_CHUNK_TOKEN_COUNT = 413
PLAIN_FILE_NAME = "plain.json"
SPECIAL_FILE_NAME = "special.json"
QWEN_FILE_NAME = "qwen.json"
DEFAULT_QUERY_PREFIX = "query: "
DEFAULT_DOCUMENT_PREFIX = "passage: "

EMBEDDING_CASES = [
    pytest.param(False, "", "", id="no-special-no-prefix"),
    pytest.param(
        False, DEFAULT_QUERY_PREFIX, DEFAULT_DOCUMENT_PREFIX, id="no-special-prefix"
    ),
    pytest.param(True, "", "", id="special-no-prefix"),
    pytest.param(
        True, DEFAULT_QUERY_PREFIX, DEFAULT_DOCUMENT_PREFIX, id="special-prefix"
    ),
]


@pytest.fixture(autouse=True)
def clear_token_counter_cache() -> Iterator[None]:
    clear_loaded_token_counters()
    yield
    clear_loaded_token_counters()


def build_words_text(word_count: int) -> str:
    return " ".join(["w"] * word_count)


def write_embedding_tokenizer(directory: Path, adds_special_tokens: bool) -> Path:
    if adds_special_tokens:
        return write_special_token_tokenizer_file(directory / SPECIAL_FILE_NAME, ["w"])
    return write_word_level_tokenizer_file(
        directory / PLAIN_FILE_NAME, WHITESPACE_PRE_TOKENIZER, ["w"]
    )


def build_settings_with_embedding_tokenizer(
    directory: Path, adds_special_tokens: bool, query_prefix: str, document_prefix: str
) -> Settings:
    return build_test_settings(directory).model_copy(
        update={
            "embedding": EmbeddingSettings(
                query_prefix=query_prefix,
                document_prefix=document_prefix,
                tokenizer_file=write_embedding_tokenizer(
                    directory, adds_special_tokens
                ),
            )
        }
    )


def rerank_chunk_of(counter: Callable[[str], int], chunk_token_count: int) -> None:
    step = RerankStep(build_reranker(max_input_tokens=RERANK_LIMIT), counter)
    step.rerank_chunks(
        build_words_text(QUERY_TOKEN_COUNT),
        build_retrieved_chunks(
            [build_chunk("doc-1#0", build_words_text(chunk_token_count))]
        ),
        1,
    )


@pytest.mark.parametrize(
    ("adds_special", "query_prefix", "document_prefix"), EMBEDDING_CASES
)
def test_rerank_accepts_a_511_token_input_for_every_embedding_tokenizer_setup(
    tmp_path: Path, adds_special: bool, query_prefix: str, document_prefix: str
) -> None:
    settings = build_settings_with_embedding_tokenizer(
        tmp_path, adds_special, query_prefix, document_prefix
    )
    rerank_chunk_of(select_rerank_token_counter(settings), FITTING_CHUNK_TOKEN_COUNT)


@pytest.mark.parametrize(
    ("adds_special", "query_prefix", "document_prefix"), EMBEDDING_CASES
)
def test_rerank_rejects_a_513_token_input_for_every_embedding_tokenizer_setup(
    tmp_path: Path, adds_special: bool, query_prefix: str, document_prefix: str
) -> None:
    settings = build_settings_with_embedding_tokenizer(
        tmp_path, adds_special, query_prefix, document_prefix
    )
    with pytest.raises(RetrievalError, match="재순위 입력이 한도를 넘는다"):
        rerank_chunk_of(
            select_rerank_token_counter(settings), OVERFLOWING_CHUNK_TOKEN_COUNT
        )


def test_rerank_counter_uses_the_chunking_tokenizer_file_when_one_is_set(
    tmp_path: Path,
) -> None:
    qwen_file = write_word_level_tokenizer_file(
        tmp_path / QWEN_FILE_NAME, WHITESPACE_PRE_TOKENIZER, ["w"]
    )
    settings = build_settings_with_embedding_tokenizer(
        tmp_path, True, DEFAULT_QUERY_PREFIX, DEFAULT_DOCUMENT_PREFIX
    ).model_copy(update={"chunking": ChunkingSettings(tokenizer_file=qwen_file)})
    counter = select_rerank_token_counter(settings)
    assert counter(build_words_text(QUERY_TOKEN_COUNT)) == QUERY_TOKEN_COUNT


def test_rerank_counter_counts_whitespace_words_without_any_tokenizer_file(
    tmp_path: Path,
) -> None:
    counter = select_rerank_token_counter(build_test_settings(tmp_path))
    assert counter is count_whitespace_tokens
