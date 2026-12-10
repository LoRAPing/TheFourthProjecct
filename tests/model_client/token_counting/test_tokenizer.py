import json
import logging
from collections.abc import Iterator
from pathlib import Path

import pytest

from kant4.model_client.token_counting import (
    TokenizerLoadError,
    clear_loaded_token_counters,
    load_token_counter,
    load_tokenizer_file_label,
)
from kant4.shared_model.errors import ContractError
from tests.model_client.token_counting.tokenizer_files import (
    WHITESPACE_PRE_TOKENIZER,
    write_word_level_tokenizer_file,
)

SAMPLE_TEXT = "a,b c"
SAMPLE_TEXT_TOKEN_COUNT = 4
SAMPLE_TEXT_WORD_COUNT = 2
TRUNCATION_MAX_LENGTH = 5
LONG_TEXT = "a b c a b c a b c"
LONG_TEXT_TOKEN_COUNT = 9
HASH_LENGTH = 12


@pytest.fixture(autouse=True)
def clear_token_counter_cache() -> Iterator[None]:
    clear_loaded_token_counters()
    yield
    clear_loaded_token_counters()


def write_synthetic_tokenizer(directory: Path) -> Path:
    return write_word_level_tokenizer_file(
        directory / "tokenizer.json", WHITESPACE_PRE_TOKENIZER, ["a", "b", "c", ","]
    )


def test_load_token_counter_counts_tokens_of_the_file_without_special_tokens(
    tmp_path: Path,
) -> None:
    count_tokens = load_token_counter(write_synthetic_tokenizer(tmp_path))
    assert count_tokens(SAMPLE_TEXT) == SAMPLE_TEXT_TOKEN_COUNT
    assert count_tokens(SAMPLE_TEXT) != SAMPLE_TEXT_WORD_COUNT
    assert count_tokens("") == 0


def test_load_token_counter_builds_one_counter_per_file(tmp_path: Path) -> None:
    tokenizer_file = write_synthetic_tokenizer(tmp_path)
    assert load_token_counter(tokenizer_file) is load_token_counter(tokenizer_file)


def test_load_token_counter_reports_a_missing_file_with_a_named_error_and_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    missing_file = tmp_path / "missing-folder" / "tokenizer.json"
    with pytest.raises(TokenizerLoadError, match="TOKENIZER_FILE") as error_info:
        load_token_counter(missing_file)
    assert isinstance(error_info.value, ContractError)
    assert error_info.value.__cause__ is not None
    assert "action=load_tokenizer" in caplog.text
    assert "error=TokenizerLoadError" in caplog.text
    assert "missing-folder" not in caplog.text
    assert "missing-folder" not in error_info.value.message


def test_load_token_counter_reports_a_broken_file_with_a_named_error_and_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING)
    broken_file = tmp_path / "tokenizer.json"
    broken_file.write_text("{not a tokenizer", encoding="utf-8")
    with pytest.raises(TokenizerLoadError):
        load_token_counter(broken_file)
    assert "action=load_tokenizer" in caplog.text
    assert "error=TokenizerLoadError" in caplog.text
    assert "not a tokenizer" not in caplog.text


def write_truncating_tokenizer(directory: Path) -> Path:
    tokenizer_file = write_synthetic_tokenizer(directory)
    definition = json.loads(tokenizer_file.read_text(encoding="utf-8"))
    definition["truncation"] = {
        "direction": "Right",
        "max_length": TRUNCATION_MAX_LENGTH,
        "strategy": "LongestFirst",
        "stride": 0,
    }
    tokenizer_file.write_text(json.dumps(definition), encoding="utf-8")
    return tokenizer_file


def test_load_token_counter_ignores_the_truncation_of_the_file(
    tmp_path: Path,
) -> None:
    count_tokens = load_token_counter(write_truncating_tokenizer(tmp_path))
    assert count_tokens(LONG_TEXT) == LONG_TEXT_TOKEN_COUNT


def test_load_tokenizer_file_label_includes_a_content_hash(tmp_path: Path) -> None:
    label = load_tokenizer_file_label(write_synthetic_tokenizer(tmp_path))
    name, content_hash = label.split("@")
    assert name == "tokenizer.json"
    assert len(content_hash) == HASH_LENGTH


def test_load_tokenizer_file_label_differs_for_different_content(
    tmp_path: Path,
) -> None:
    first_directory = tmp_path / "first"
    second_directory = tmp_path / "second"
    first_directory.mkdir()
    second_directory.mkdir()
    first_label = load_tokenizer_file_label(write_synthetic_tokenizer(first_directory))
    second_label = load_tokenizer_file_label(
        write_truncating_tokenizer(second_directory)
    )
    assert first_label != second_label


def test_load_tokenizer_file_label_reports_a_missing_file_with_a_named_error(
    tmp_path: Path,
) -> None:
    with pytest.raises(TokenizerLoadError):
        load_tokenizer_file_label(tmp_path / "absent.json")


def test_load_tokenizer_file_label_is_cached_until_cleared(tmp_path: Path) -> None:
    tokenizer_file = write_synthetic_tokenizer(tmp_path)
    first_label = load_tokenizer_file_label(tokenizer_file)
    tokenizer_file.write_text(
        tokenizer_file.read_text(encoding="utf-8") + " ", encoding="utf-8"
    )
    assert load_tokenizer_file_label(tokenizer_file) == first_label
    clear_loaded_token_counters()
    assert load_tokenizer_file_label(tokenizer_file) != first_label
