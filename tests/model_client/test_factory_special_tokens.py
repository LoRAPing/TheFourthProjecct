from collections.abc import Iterator
from pathlib import Path

import pytest

from kant4.model_client.factory import create_embedder
from kant4.model_client.token_counting import (
    clear_loaded_token_counters,
    load_token_counter,
)
from kant4.shared_model.errors import IngestError, InvalidInputError
from kant4.util import EmbeddingSettings, Settings
from tests.model_client.token_counting.tokenizer_files import (
    write_special_token_tokenizer_file,
)

BODY_TEXT = "a b c d e"
BODY_TOKEN_COUNT = 5
SPECIAL_TOKEN_COUNT = 2
EMBEDDER_LIMIT = 5
SHORT_BODY_TEXT = "a b c"
SHORT_BODY_TOKEN_COUNT = 3


@pytest.fixture(autouse=True)
def clear_token_counter_cache() -> Iterator[None]:
    clear_loaded_token_counters()
    yield
    clear_loaded_token_counters()


def build_special_token_settings(
    tokenizer_file: Path, document_prefix: str
) -> Settings:
    return Settings(
        embedding=EmbeddingSettings(
            max_input_tokens=EMBEDDER_LIMIT,
            query_prefix=document_prefix,
            document_prefix=document_prefix,
            tokenizer_file=tokenizer_file,
        )
    )


def write_special_token_file(directory: Path) -> Path:
    return write_special_token_tokenizer_file(
        directory / "special.json", ["a", "b", "c", "d", "e"]
    )


def test_embedder_counts_the_special_tokens_the_tokenizer_adds(tmp_path: Path) -> None:
    embedder = create_embedder(
        build_special_token_settings(write_special_token_file(tmp_path), "")
    )
    assert embedder.count_tokens(BODY_TEXT) == BODY_TOKEN_COUNT + SPECIAL_TOKEN_COUNT


def test_default_token_counter_ignores_the_special_tokens(tmp_path: Path) -> None:
    count_tokens = load_token_counter(write_special_token_file(tmp_path))
    assert count_tokens(BODY_TEXT) == BODY_TOKEN_COUNT


def test_both_counting_modes_of_one_file_are_cached_separately(tmp_path: Path) -> None:
    tokenizer_file = write_special_token_file(tmp_path)
    plain_counter = load_token_counter(tokenizer_file)
    special_counter = load_token_counter(tokenizer_file, add_special_tokens=True)
    assert plain_counter is not special_counter
    assert special_counter is load_token_counter(
        tokenizer_file, add_special_tokens=True
    )
    assert special_counter(BODY_TEXT) - plain_counter(BODY_TEXT) == SPECIAL_TOKEN_COUNT


def test_embedder_rejects_a_document_that_only_exceeds_the_limit_with_special_tokens(
    tmp_path: Path,
) -> None:
    embedder = create_embedder(
        build_special_token_settings(write_special_token_file(tmp_path), "")
    )
    with pytest.raises(IngestError):
        embedder.embed_chunks([BODY_TEXT])
    assert len(embedder.embed_chunks([SHORT_BODY_TEXT])) == 1


def test_embedder_rejects_a_query_that_only_exceeds_the_limit_with_special_tokens(
    tmp_path: Path,
) -> None:
    embedder = create_embedder(
        build_special_token_settings(write_special_token_file(tmp_path), "")
    )
    with pytest.raises(InvalidInputError):
        embedder.embed_query(BODY_TEXT)


def test_embedder_encodes_the_prefix_and_body_as_one_string_before_adding_tokens(
    tmp_path: Path,
) -> None:
    embedder = create_embedder(
        build_special_token_settings(write_special_token_file(tmp_path), "a ")
    )
    assert (
        embedder.count_tokens(SHORT_BODY_TEXT)
        == 1 + SHORT_BODY_TOKEN_COUNT + SPECIAL_TOKEN_COUNT
    )
