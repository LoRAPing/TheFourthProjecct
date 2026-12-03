import runpy
import sys
from collections.abc import Sequence

import pytest

from kant4.app.cli import run_cli_command
from kant4.app.cli.dispatcher import COMMAND_RUNNERS, build_cli_usage
from kant4.app.cli.exit_codes import EXIT_INVALID_INPUT, EXIT_SUCCESS
from kant4.shared_model.types import AnswerStatus, QueryResponse
from kant4.util import Settings
from tests.rag.builders import SAMPLE_QUESTION

STUB_EXIT_CODE = 9


def install_recording_runner(
    monkeypatch: pytest.MonkeyPatch, command_name: str
) -> list[Sequence[str]]:
    received_arguments: list[Sequence[str]] = []

    def run_stub_command(arguments: Sequence[str]) -> int:
        received_arguments.append(arguments)
        return STUB_EXIT_CODE

    monkeypatch.setitem(COMMAND_RUNNERS, command_name, run_stub_command)
    return received_arguments


def test_build_cli_usage_names_every_command() -> None:
    usage = build_cli_usage()
    assert usage == (
        "usage: python -m kant4.app.cli {index,ask,make-target-dataset} ..."
    )


@pytest.mark.parametrize("command_name", ["index", "ask", "make-target-dataset"])
def test_run_cli_command_hands_the_rest_of_the_arguments_to_the_command(
    monkeypatch: pytest.MonkeyPatch, command_name: str
) -> None:
    received_arguments = install_recording_runner(monkeypatch, command_name)
    assert run_cli_command([command_name, "--flag", "value"]) == STUB_EXIT_CODE
    assert received_arguments == [["--flag", "value"]]


@pytest.mark.parametrize("arguments", [[], ["unknown"], ["--rebuild"]])
def test_run_cli_command_exits_2_with_usage_for_missing_or_unknown_command(
    arguments: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_cli_command(arguments) == EXIT_INVALID_INPUT
    captured = capsys.readouterr()
    assert captured.out == ""
    assert build_cli_usage() in captured.err
    assert "명령은 index, ask, make-target-dataset 중 하나여야 한다" in captured.err


@pytest.mark.parametrize("help_flag", ["-h", "--help"])
def test_run_cli_command_prints_usage_to_stdout_for_help_flags(
    help_flag: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_cli_command([help_flag]) == EXIT_SUCCESS
    captured = capsys.readouterr()
    assert captured.out == f"{build_cli_usage()}\n"
    assert captured.err == ""


def test_run_cli_command_indexes_and_then_answers_through_the_real_commands(
    app_settings: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    del app_settings
    assert run_cli_command(["index"]) == EXIT_SUCCESS
    capsys.readouterr()
    assert run_cli_command(["ask", SAMPLE_QUESTION, "--mode", "naive"]) == EXIT_SUCCESS
    response = QueryResponse.model_validate_json(capsys.readouterr().out)
    assert response.status is AnswerStatus.ANSWERED


def test_module_entry_point_exits_with_the_code_of_the_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["kant4.app.cli", "--help"])
    with pytest.raises(SystemExit) as raised:
        runpy.run_module("kant4.app.cli", run_name="__main__")
    assert raised.value.code == EXIT_SUCCESS
    assert build_cli_usage() in capsys.readouterr().out


def test_module_entry_point_exits_with_2_for_an_unknown_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["kant4.app.cli", "unknown"])
    with pytest.raises(SystemExit) as raised:
        runpy.run_module("kant4.app.cli", run_name="__main__")
    assert raised.value.code == EXIT_INVALID_INPUT
    assert build_cli_usage() in capsys.readouterr().err
