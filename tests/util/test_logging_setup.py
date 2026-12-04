import logging
from collections.abc import Iterator

import pytest
from pydantic import SecretStr

from kant4.util import (
    EmbeddingSettings,
    LogLevel,
    ModelEndpointSettings,
    Settings,
    configure_logging,
)
from kant4.util.logging_setup import LOG_HANDLER_NAME, SecretMaskingFormatter

SAMPLE_CREDENTIAL = "sample-credential-value"


def build_record(message: str, *args: str) -> logging.LogRecord:
    return logging.LogRecord(
        name="kant4.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg=message,
        args=args,
        exc_info=None,
    )


def find_named_handlers() -> list[logging.Handler]:
    return [
        handler
        for handler in logging.getLogger().handlers
        if handler.get_name() == LOG_HANDLER_NAME
    ]


def build_settings_with_token() -> Settings:
    endpoint = ModelEndpointSettings(
        model_name="model", api_token=SecretStr(SAMPLE_CREDENTIAL)
    )
    return Settings(embedding=EmbeddingSettings(endpoint=endpoint))


@pytest.fixture(autouse=True)
def restore_root_logger() -> Iterator[None]:
    root_logger = logging.getLogger()
    original_level = root_logger.level
    original_handlers = list(root_logger.handlers)
    original_httpx_level = logging.getLogger("httpx").level
    yield
    for handler in list(root_logger.handlers):
        if handler not in original_handlers:
            root_logger.removeHandler(handler)
    root_logger.setLevel(original_level)
    logging.getLogger("httpx").setLevel(original_httpx_level)


@pytest.mark.parametrize(
    ("level", "expected_level"),
    [
        (LogLevel.DEBUG, logging.DEBUG),
        (LogLevel.INFO, logging.INFO),
        (LogLevel.WARNING, logging.WARNING),
        (LogLevel.ERROR, logging.ERROR),
    ],
)
def test_configure_logging_sets_root_level_from_settings(
    level: LogLevel, expected_level: int
) -> None:
    configure_logging(Settings(log_level=level))
    assert logging.getLogger().level == expected_level


def test_configure_logging_blocks_httpx_info_but_passes_warning() -> None:
    configure_logging(Settings(log_level=LogLevel.INFO))
    httpx_logger = logging.getLogger("httpx")
    assert not httpx_logger.isEnabledFor(logging.INFO)
    assert httpx_logger.isEnabledFor(logging.WARNING)


def test_configure_logging_keeps_kant4_warning_visible(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(Settings(log_level=LogLevel.INFO))
    logging.getLogger("kant4.sample").warning("재시도 경고")
    assert "재시도 경고" in capsys.readouterr().err


def test_configure_logging_adds_one_named_handler_even_when_called_twice() -> None:
    configure_logging(Settings())
    configure_logging(Settings())
    assert len(find_named_handlers()) == 1


def test_configure_logging_keeps_handlers_it_did_not_add() -> None:
    other_handler = logging.NullHandler()
    logging.getLogger().addHandler(other_handler)
    configure_logging(Settings())
    assert other_handler in logging.getLogger().handlers


def test_configured_handler_masks_known_token_in_message() -> None:
    configure_logging(build_settings_with_token())
    handler = find_named_handlers()[0]
    formatted_text = handler.format(build_record("호출 실패 %s", SAMPLE_CREDENTIAL))
    assert SAMPLE_CREDENTIAL not in formatted_text
    assert "***" in formatted_text


def test_configured_handler_masks_known_token_in_exception_text() -> None:
    configure_logging(build_settings_with_token())
    handler = find_named_handlers()[0]
    try:
        raise ConnectionError(f"failed with {SAMPLE_CREDENTIAL}")
    except ConnectionError as error:
        record = build_record("호출 실패")
        record.exc_info = (type(error), error, error.__traceback__)
    assert SAMPLE_CREDENTIAL not in handler.format(record)


def test_secret_masking_formatter_masks_credential_shaped_text() -> None:
    formatter = SecretMaskingFormatter(())
    formatted_text = formatter.format(build_record("Authorization: Bearer abc.def-123"))
    assert "abc.def-123" not in formatted_text


def test_secret_masking_formatter_keeps_ordinary_message() -> None:
    formatter = SecretMaskingFormatter(())
    formatted_text = formatter.format(build_record("검색 %s건", "3"))
    assert formatted_text.endswith("검색 3건")


def test_secret_masking_formatter_masks_email_in_message() -> None:
    formatter = SecretMaskingFormatter(())
    formatted_text = formatter.format(build_record("보낸 사람 %s", "kim@example.com"))
    assert "kim@example.com" not in formatted_text
    assert formatted_text.endswith("보낸 사람 [EMAIL]")


def test_secret_masking_formatter_masks_email_in_traceback() -> None:
    formatter = SecretMaskingFormatter(())
    try:
        raise ValueError("bad address kim@example.com")
    except ValueError as error:
        record = build_record("호출 실패")
        record.exc_info = (type(error), error, error.__traceback__)
    formatted_text = formatter.format(record)
    assert "kim@example.com" not in formatted_text
    assert "bad address [EMAIL]" in formatted_text


def test_secret_masking_formatter_keeps_text_without_email() -> None:
    formatter = SecretMaskingFormatter(())
    formatted_text = formatter.format(build_record("연락처 없음 %s", "a @ b"))
    assert formatted_text.endswith("연락처 없음 a @ b")
