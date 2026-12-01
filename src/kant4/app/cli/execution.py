from collections.abc import Callable

from kant4.app.cli.console import write_error_line
from kant4.app.cli.exit_codes import (
    EXIT_INVALID_INPUT,
    EXIT_PROCESSING_FAILED,
)
from kant4.shared_model.errors import ContractError, InvalidInputError
from kant4.util import Settings, SettingsError, configure_logging, load_settings


def report_contract_error(error: ContractError) -> int:
    write_error_line(f"오류({error.code.value}): {error.message}")
    if isinstance(error, InvalidInputError):
        return EXIT_INVALID_INPUT
    return EXIT_PROCESSING_FAILED


def run_command_with_settings(command: Callable[[Settings], int]) -> int:
    try:
        settings = load_settings()
    except SettingsError as error:
        write_error_line(f"설정 오류: {error}")
        return EXIT_INVALID_INPUT
    configure_logging(settings)
    try:
        return command(settings)
    except ContractError as error:
        return report_contract_error(error)
