import json
from pathlib import Path

from pydantic import JsonValue

UNKNOWN_WORD_MARKER = "[UNK]"
WHITESPACE_PRE_TOKENIZER: dict[str, JsonValue] = {"type": "Whitespace"}
CHARACTER_PRE_TOKENIZER: dict[str, JsonValue] = {
    "type": "Split",
    "pattern": {"Regex": "."},
    "behavior": "Isolated",
    "invert": False,
}


def write_word_level_tokenizer_file(
    tokenizer_file: Path,
    pre_tokenizer: dict[str, JsonValue],
    words: list[str],
) -> Path:
    vocabulary = {
        word: position for position, word in enumerate([UNKNOWN_WORD_MARKER, *words])
    }
    tokenizer_definition: dict[str, JsonValue] = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": pre_tokenizer,
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "WordLevel",
            "vocab": dict(vocabulary),
            "unk_token": UNKNOWN_WORD_MARKER,
        },
    }
    tokenizer_file.write_text(json.dumps(tokenizer_definition), encoding="utf-8")
    return tokenizer_file
