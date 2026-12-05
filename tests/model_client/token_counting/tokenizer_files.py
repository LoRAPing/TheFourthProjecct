import json
from pathlib import Path

from pydantic import JsonValue
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

UNKNOWN_WORD_MARKER = "[UNK]"
SEQUENCE_OPENING_MARKER = "[CLS]"
SEQUENCE_CLOSING_MARKER = "[SEP]"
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


def write_special_token_tokenizer_file(tokenizer_file: Path, words: list[str]) -> Path:
    vocabulary = {
        token: position
        for position, token in enumerate(
            [
                UNKNOWN_WORD_MARKER,
                SEQUENCE_OPENING_MARKER,
                SEQUENCE_CLOSING_MARKER,
                *words,
            ]
        )
    }
    tokenizer = Tokenizer(WordLevel(vocabulary, unk_token=UNKNOWN_WORD_MARKER))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(
        single=f"{SEQUENCE_OPENING_MARKER} $A {SEQUENCE_CLOSING_MARKER}",
        special_tokens=[
            (SEQUENCE_OPENING_MARKER, vocabulary[SEQUENCE_OPENING_MARKER]),
            (SEQUENCE_CLOSING_MARKER, vocabulary[SEQUENCE_CLOSING_MARKER]),
        ],
    )
    tokenizer.save(str(tokenizer_file))
    return tokenizer_file
