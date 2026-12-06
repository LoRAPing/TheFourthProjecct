from pathlib import Path

import pytest

from kant4.util import Settings, SettingsError, load_settings

HTTP_EMBEDDING_ENVIRON = {
    "EMBEDDING_TRANSPORT": "http",
    "EMBEDDING_BASE_URL": "https://models.invalid/v1",
    "EMBEDDING_API_TOKEN": "sample-value",
}


def test_embedding_tokenizer_file_defaults_to_none() -> None:
    assert Settings().embedding.tokenizer_file is None


def test_load_settings_reads_the_embedding_tokenizer_file() -> None:
    settings = load_settings({"EMBEDDING_TOKENIZER_FILE": "models/embedding.json"})
    assert settings.embedding.tokenizer_file == Path("models/embedding.json")


def test_load_settings_keeps_chunk_and_embedding_tokenizer_files_apart() -> None:
    settings = load_settings(
        {
            "TOKENIZER_FILE": "models/qwen.json",
            "EMBEDDING_TOKENIZER_FILE": "models/embedding.json",
        }
    )
    assert settings.chunking.tokenizer_file == Path("models/qwen.json")
    assert settings.embedding.tokenizer_file == Path("models/embedding.json")


def test_load_settings_rejects_http_embedding_without_a_tokenizer_file() -> None:
    with pytest.raises(SettingsError, match="EMBEDDING_TOKENIZER_FILE"):
        load_settings(HTTP_EMBEDDING_ENVIRON)


def test_load_settings_accepts_http_embedding_with_a_tokenizer_file() -> None:
    settings = load_settings(
        {**HTTP_EMBEDDING_ENVIRON, "EMBEDDING_TOKENIZER_FILE": "models/embedding.json"}
    )
    assert settings.embedding.tokenizer_file == Path("models/embedding.json")
