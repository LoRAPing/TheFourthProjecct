import logging
from collections.abc import Callable
from pathlib import Path

from tokenizers import Tokenizer

from kant4.model_client.token_counting.errors import TokenizerLoadError
from kant4.util import InstanceCache

logger = logging.getLogger(__name__)

LOAD_TOKENIZER_ACTION = "load_tokenizer"

LOADED_TOKEN_COUNTERS: InstanceCache[Path, Callable[[str], int]] = InstanceCache()


def build_token_counter(tokenizer: Tokenizer) -> Callable[[str], int]:
    def count_tokenizer_tokens(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    return count_tokenizer_tokens


def read_token_counter(tokenizer_file: Path) -> Callable[[str], int]:
    try:
        tokenizer = Tokenizer.from_file(str(tokenizer_file))
    except Exception as error:
        logger.warning(
            "토크나이저 로드 실패 action=%s error=%s",
            LOAD_TOKENIZER_ACTION,
            TokenizerLoadError.__name__,
        )
        raise TokenizerLoadError(
            f"토크나이저 파일을 읽지 못했다: {tokenizer_file.name}. "
            "TOKENIZER_FILE · EMBEDDING_TOKENIZER_FILE 경로와 "
            "tokenizer.json 형식을 확인한다"
        ) from error
    return build_token_counter(tokenizer)


def load_token_counter(tokenizer_file: Path) -> Callable[[str], int]:
    return LOADED_TOKEN_COUNTERS.find_or_build_instance(
        tokenizer_file.resolve(), lambda: read_token_counter(tokenizer_file)
    )


def clear_loaded_token_counters() -> None:
    LOADED_TOKEN_COUNTERS.clear_instances()
