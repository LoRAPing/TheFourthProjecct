import pytest

from kant4.app.cli.arguments import (
    CLI_PROGRAM_NAME,
    CliUsageError,
    CommandArgumentParser,
    report_usage_error,
)
from kant4.app.cli.exit_codes import EXIT_INVALID_INPUT

PARSED_COUNT = 3
EXPECTED_INVALID_INPUT_CODE = 2


def build_parser() -> CommandArgumentParser:
    parser = CommandArgumentParser(prog=f"{CLI_PROGRAM_NAME} sample")
    parser.add_argument("--count", type=int, required=True)
    return parser


def test_parser_raises_usage_error_with_usage_and_reason_instead_of_exiting() -> None:
    with pytest.raises(CliUsageError) as raised:
        build_parser().parse_args([])
    message = str(raised.value)
    assert message.startswith(f"usage: {CLI_PROGRAM_NAME} sample")
    assert "--count" in message


def test_parser_raises_usage_error_for_unknown_argument() -> None:
    with pytest.raises(CliUsageError, match="unrecognized arguments"):
        build_parser().parse_args(["--count", "1", "--other"])


def test_parser_returns_values_for_valid_arguments() -> None:
    assert build_parser().parse_args(["--count", "3"]).count == PARSED_COUNT


def test_report_usage_error_writes_stderr_and_returns_invalid_input_code(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = report_usage_error(CliUsageError("usage: x\nx: error: bad\n"))
    captured = capsys.readouterr()
    assert exit_code == EXIT_INVALID_INPUT == EXPECTED_INVALID_INPUT_CODE
    assert captured.err == "usage: x\nx: error: bad\n"
    assert captured.out == ""
