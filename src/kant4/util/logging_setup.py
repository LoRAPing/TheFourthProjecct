import logging
from collections.abc import Sequence

from kant4.util.secret_masking import (
    collect_secret_values,
    mask_email_addresses,
    mask_known_secret_values,
    mask_secret_values,
)
from kant4.util.settings import Settings

LOG_HANDLER_NAME = "kant4-console"
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"
HTTP_CLIENT_LOGGER_NAME = "httpx"
HTTP_CLIENT_LOG_LEVEL = logging.WARNING


class SecretMaskingFormatter(logging.Formatter):
    def __init__(self, secret_values: Sequence[str]) -> None:
        super().__init__(LOG_FORMAT)
        self._secret_values = tuple(secret_values)

    def format(self, record: logging.LogRecord) -> str:
        formatted_text = super().format(record)
        secrets_masked = mask_known_secret_values(
            mask_secret_values(formatted_text), self._secret_values
        )
        return mask_email_addresses(secrets_masked)


def remove_named_handlers(logger: logging.Logger, handler_name: str) -> None:
    for handler in list(logger.handlers):
        if handler.get_name() == handler_name:
            logger.removeHandler(handler)
            handler.close()


def configure_logging(settings: Settings) -> None:
    root_logger = logging.getLogger()
    remove_named_handlers(root_logger, LOG_HANDLER_NAME)
    handler = logging.StreamHandler()
    handler.set_name(LOG_HANDLER_NAME)
    handler.setFormatter(SecretMaskingFormatter(collect_secret_values(settings)))
    root_logger.addHandler(handler)
    root_logger.setLevel(logging.getLevelNamesMapping()[settings.log_level.value])
    logging.getLogger(HTTP_CLIENT_LOGGER_NAME).setLevel(HTTP_CLIENT_LOG_LEVEL)
