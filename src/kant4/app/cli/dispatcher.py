from collections.abc import Callable, Sequence

from kant4.app.cli.arguments import CLI_PROGRAM_NAME
from kant4.app.cli.ask_question_command import run_ask_question_command
from kant4.app.cli.console import write_error_line, write_output_line
from kant4.app.cli.exit_codes import EXIT_INVALID_INPUT, EXIT_SUCCESS
from kant4.app.cli.index_command import run_build_index_command
from kant4.app.cli.target_dataset_command import run_make_target_dataset_command

COMMAND_RUNNERS: dict[str, Callable[[Sequence[str]], int]] = {
    "index": run_build_index_command,
    "ask": run_ask_question_command,
    "make-target-dataset": run_make_target_dataset_command,
}
HELP_FLAGS = ("-h", "--help")


def build_cli_usage() -> str:
    command_names = ",".join(COMMAND_RUNNERS)
    return f"usage: {CLI_PROGRAM_NAME} {{{command_names}}} ..."


def run_cli_command(arguments: Sequence[str]) -> int:
    if arguments and arguments[0] in HELP_FLAGS:
        write_output_line(build_cli_usage())
        return EXIT_SUCCESS
    command_runner = COMMAND_RUNNERS.get(arguments[0]) if arguments else None
    if command_runner is None:
        write_error_line(build_cli_usage())
        write_error_line(f"명령은 {', '.join(COMMAND_RUNNERS)} 중 하나여야 한다")
        return EXIT_INVALID_INPUT
    return command_runner(arguments[1:])
