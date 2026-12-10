from pathlib import Path

import pytest
from pydantic import ValidationError

from kant4.util import ChunkingSettings, Settings, SettingsError, load_settings

DEFAULT_TARGET_TOKENS = 400
DEFAULT_MAX_TOKENS = 512
SAMPLE_TARGET_TOKENS = 200
SAMPLE_MAX_TOKENS = 300


def test_chunking_settings_default_to_400_target_512_max_and_no_tokenizer() -> None:
    chunking_settings = Settings().chunking
    assert chunking_settings.target_tokens == DEFAULT_TARGET_TOKENS
    assert chunking_settings.max_tokens == DEFAULT_MAX_TOKENS
    assert chunking_settings.tokenizer_file is None


@pytest.mark.parametrize(
    ("target_tokens", "max_tokens"), [(0, 512), (400, 0), (513, 512)]
)
def test_chunking_settings_reject_a_limit_below_one_or_a_target_above_the_max(
    target_tokens: int, max_tokens: int
) -> None:
    with pytest.raises(ValidationError):
        ChunkingSettings(target_tokens=target_tokens, max_tokens=max_tokens)


def test_load_settings_reads_the_three_chunking_variables() -> None:
    settings = load_settings(
        {
            "CHUNK_TARGET_TOKENS": str(SAMPLE_TARGET_TOKENS),
            "CHUNK_MAX_TOKENS": str(SAMPLE_MAX_TOKENS),
            "TOKENIZER_FILE": "models/tokenizer.json",
        }
    )
    assert settings.chunking.target_tokens == SAMPLE_TARGET_TOKENS
    assert settings.chunking.max_tokens == SAMPLE_MAX_TOKENS
    assert settings.chunking.tokenizer_file == Path("models/tokenizer.json")


def test_load_settings_keeps_the_chunking_defaults_for_empty_variables() -> None:
    settings = load_settings(
        {"CHUNK_TARGET_TOKENS": "", "CHUNK_MAX_TOKENS": "", "TOKENIZER_FILE": ""}
    )
    assert settings.chunking == ChunkingSettings()


def test_load_settings_rejects_a_target_above_the_max_naming_the_variable() -> None:
    with pytest.raises(SettingsError, match="CHUNK_TARGET_TOKENS"):
        load_settings({"CHUNK_TARGET_TOKENS": "600", "CHUNK_MAX_TOKENS": "512"})


def test_load_settings_rejects_a_default_target_above_a_smaller_max() -> None:
    with pytest.raises(SettingsError, match="CHUNK_TARGET_TOKENS"):
        load_settings({"CHUNK_MAX_TOKENS": "100"})


@pytest.mark.parametrize("name", ["CHUNK_TARGET_TOKENS", "CHUNK_MAX_TOKENS"])
def test_load_settings_rejects_a_chunk_limit_below_one(name: str) -> None:
    with pytest.raises(SettingsError, match=name):
        load_settings({name: "0"})
