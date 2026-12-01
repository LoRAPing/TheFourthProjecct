import argparse
from typing import NoReturn

from kant4.app.cli.console import write_error_line
from kant4.app.cli.exit_codes import EXIT_INVALID_INPUT

CLI_PROGRAM_NAME = "python -m kant4.app.cli"


class CliUsageError(Exception):
    pass


class CommandArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise CliUsageError(f"{self.format_usage()}{self.prog}: error: {message}")


def report_usage_error(error: CliUsageError) -> int:
    write_error_line(str(error).rstrip())
    return EXIT_INVALID_INPUT
