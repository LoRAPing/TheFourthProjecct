import json
from pathlib import Path

import pytest
from pydantic import SecretStr

from kant4.model_client.factory import create_embedder
from kant4.model_client.token_counting import TokenizerLoadError
from kant4.shared_model.errors import IngestError, InvalidInputError
from kant4.util import EmbeddingSettings, ModelEndpointSettings, Settings, TransportKind
from tests.model_client.token_counting.tokenizer_files import (
    CHARACTER_PRE_TOKENIZER,
    write_word_level_tokenizer_file,
)

TOKENIZER_FILE_NAME = "embedding-tokenizer.json"
DIMENSION = 8
MAX_INPUT_TOKENS = 5
CHARACTER_COUNT = 6
LONG_TEXT = "가나다라마바사아자차"
TEXT_WITH_ONE_WORD_AND_SIX_CHARACTERS = "가나다라마바"


def build_settings(transport: TransportKind, tokenizer_file: Path | None) -> Settings:
    return Settings(
        embedding=EmbeddingSettings(
            endpoint=ModelEndpointSettings(
                transport=transport,
                base_url="https://models.invalid/v1",
                model_name="custom-embedding",
                api_token=SecretStr("sample-value"),
            ),
            dimension=DIMENSION,
            max_input_tokens=MAX_INPUT_TOKENS,
            query_prefix="",
            document_prefix="",
            tokenizer_file=tokenizer_file,
        )
    )


def write_character_tokenizer(directory: Path) -> Path:
    return write_word_level_tokenizer_file(
        directory / TOKENIZER_FILE_NAME, CHARACTER_PRE_TOKENIZER, []
    )


def test_embedder_counts_tokens_with_the_tokenizer_file(tmp_path: Path) -> None:
    settings = build_settings(TransportKind.FAKE, write_character_tokenizer(tmp_path))
    embedder = create_embedder(settings)
    assert (
        embedder.count_tokens(TEXT_WITH_ONE_WORD_AND_SIX_CHARACTERS) == CHARACTER_COUNT
    )


def test_embedder_checks_the_limit_with_the_tokenizer_file_count(
    tmp_path: Path,
) -> None:
    settings = build_settings(TransportKind.FAKE, write_character_tokenizer(tmp_path))
    embedder = create_embedder(settings)
    with pytest.raises(IngestError):
        embedder.embed_chunks([TEXT_WITH_ONE_WORD_AND_SIX_CHARACTERS])


def test_fake_embedder_without_a_tokenizer_file_counts_words() -> None:
    embedder = create_embedder(build_settings(TransportKind.FAKE, None))
    assert embedder.count_tokens(TEXT_WITH_ONE_WORD_AND_SIX_CHARACTERS) == 1
    assert "|tok=" not in embedder.embedder_id


def test_http_embedder_without_a_tokenizer_file_is_rejected() -> None:
    with pytest.raises(InvalidInputError, match="EMBEDDING_TOKENIZER_FILE"):
        create_embedder(build_settings(TransportKind.HTTP, None))


def test_embedder_with_a_missing_tokenizer_file_raises_load_error(
    tmp_path: Path,
) -> None:
    settings = build_settings(TransportKind.FAKE, tmp_path / "missing.json")
    with pytest.raises(TokenizerLoadError, match="EMBEDDING_TOKENIZER_FILE"):
        create_embedder(settings)


def test_embedder_id_names_the_tokenizer_file(tmp_path: Path) -> None:
    settings = build_settings(TransportKind.FAKE, write_character_tokenizer(tmp_path))
    assert f"|tok={TOKENIZER_FILE_NAME}@" in create_embedder(settings).embedder_id


def test_embedder_id_differs_when_same_named_files_have_different_content(
    tmp_path: Path,
) -> None:
    first_directory = tmp_path / "first"
    second_directory = tmp_path / "second"
    first_directory.mkdir()
    second_directory.mkdir()
    first_file = write_character_tokenizer(first_directory)
    second_file = write_word_level_tokenizer_file(
        second_directory / TOKENIZER_FILE_NAME, CHARACTER_PRE_TOKENIZER, ["a"]
    )
    first_id = create_embedder(
        build_settings(TransportKind.FAKE, first_file)
    ).embedder_id
    second_id = create_embedder(
        build_settings(TransportKind.FAKE, second_file)
    ).embedder_id
    assert first_id != second_id


def test_embedder_id_is_equal_for_same_content_in_different_places(
    tmp_path: Path,
) -> None:
    first_directory = tmp_path / "first"
    second_directory = tmp_path / "second"
    first_directory.mkdir()
    second_directory.mkdir()
    first_id = create_embedder(
        build_settings(TransportKind.FAKE, write_character_tokenizer(first_directory))
    ).embedder_id
    second_id = create_embedder(
        build_settings(TransportKind.FAKE, write_character_tokenizer(second_directory))
    ).embedder_id
    assert first_id == second_id


def test_embedder_rejects_input_longer_than_the_truncation_of_the_file(
    tmp_path: Path,
) -> None:
    tokenizer_file = write_character_tokenizer(tmp_path)
    definition = json.loads(tokenizer_file.read_text(encoding="utf-8"))
    definition["truncation"] = {
        "direction": "Right",
        "max_length": MAX_INPUT_TOKENS,
        "strategy": "LongestFirst",
        "stride": 0,
    }
    tokenizer_file.write_text(json.dumps(definition), encoding="utf-8")
    embedder = create_embedder(build_settings(TransportKind.FAKE, tokenizer_file))
    assert embedder.count_tokens(LONG_TEXT) == len(LONG_TEXT)
    with pytest.raises(IngestError):
        embedder.embed_chunks([LONG_TEXT])
