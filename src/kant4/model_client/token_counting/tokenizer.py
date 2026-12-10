import hashlib
import logging
from collections.abc import Callable
from pathlib import Path

from tokenizers import Tokenizer

from kant4.model_client.token_counting.errors import TokenizerLoadError
from kant4.util import InstanceCache

logger = logging.getLogger(__name__)

LOAD_TOKENIZER_ACTION = "load_tokenizer"
FILE_HASH_LENGTH = 12

LOADED_TOKEN_COUNTERS: InstanceCache[tuple[Path, bool], Callable[[str], int]] = (
    InstanceCache()
)
TOKENIZER_FILE_LABELS: InstanceCache[Path, str] = InstanceCache()


def build_token_counter(
    tokenizer: Tokenizer, add_special_tokens: bool = False
) -> Callable[[str], int]:
    def count_tokenizer_tokens(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=add_special_tokens).ids)

    return count_tokenizer_tokens


def build_tokenizer_load_error(tokenizer_file: Path) -> TokenizerLoadError:
    logger.warning(
        "토크나이저 로드 실패 action=%s error=%s",
        LOAD_TOKENIZER_ACTION,
        TokenizerLoadError.__name__,
    )
    return TokenizerLoadError(
        f"토크나이저 파일을 읽지 못했다: {tokenizer_file.name}. "
        "TOKENIZER_FILE · EMBEDDING_TOKENIZER_FILE 경로와 "
        "tokenizer.json 형식을 확인한다"
    )


def read_token_counter(
    tokenizer_file: Path, add_special_tokens: bool = False
) -> Callable[[str], int]:
    try:
        tokenizer = Tokenizer.from_file(str(tokenizer_file))
    except Exception as error:
        raise build_tokenizer_load_error(tokenizer_file) from error
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return build_token_counter(tokenizer, add_special_tokens)


def read_tokenizer_file_label(tokenizer_file: Path) -> str:
    try:
        file_bytes = tokenizer_file.read_bytes()
    except OSError as error:
        raise build_tokenizer_load_error(tokenizer_file) from error
    content_hash = hashlib.sha256(file_bytes).hexdigest()[:FILE_HASH_LENGTH]
    return f"{tokenizer_file.name}@{content_hash}"


def load_token_counter(
    tokenizer_file: Path, add_special_tokens: bool = False
) -> Callable[[str], int]:
    return LOADED_TOKEN_COUNTERS.find_or_build_instance(
        (tokenizer_file.resolve(), add_special_tokens),
        lambda: read_token_counter(tokenizer_file, add_special_tokens),
    )


def load_tokenizer_file_label(tokenizer_file: Path) -> str:
    return TOKENIZER_FILE_LABELS.find_or_build_instance(
        tokenizer_file.resolve(), lambda: read_tokenizer_file_label(tokenizer_file)
    )


def clear_loaded_token_counters() -> None:
    LOADED_TOKEN_COUNTERS.clear_instances()
    TOKENIZER_FILE_LABELS.clear_instances()
