import pytest

from kant4.app.cli.execution import report_contract_error, run_command_with_settings
from kant4.app.cli.exit_codes import (
    EXIT_INVALID_INPUT,
    EXIT_PROCESSING_FAILED,
    EXIT_SUCCESS,
)
from kant4.shared_model.errors import (
    ContractError,
    IndexNotReadyError,
    IngestError,
    InvalidInputError,
    ModelTimeoutError,
)
from kant4.util import Settings

COMMAND_RESULT = 7


@pytest.mark.parametrize(
    ("error", "expected_exit_code"),
    [
        (InvalidInputError("입력 문제"), EXIT_INVALID_INPUT),
        (IngestError("색인 문제"), EXIT_PROCESSING_FAILED),
        (IndexNotReadyError("색인 없음"), EXIT_PROCESSING_FAILED),
        (ModelTimeoutError("지연"), EXIT_PROCESSING_FAILED),
    ],
)
def test_report_contract_error_maps_the_error_to_an_exit_code_and_writes_it(
    error: ContractError,
    expected_exit_code: int,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert report_contract_error(error) == expected_exit_code
    captured = capsys.readouterr()
    assert captured.err == f"오류({error.code.value}): {error.message}\n"
    assert captured.out == ""


def test_run_command_with_settings_hands_the_loaded_settings_to_the_command(
    app_environment: dict[str, str],
) -> None:
    received_settings: list[Settings] = []

    def remember_settings(settings: Settings) -> int:
        received_settings.append(settings)
        return EXIT_SUCCESS

    assert run_command_with_settings(remember_settings) == EXIT_SUCCESS
    assert received_settings[0].index.name == app_environment["INDEX_NAME"]


def test_run_command_with_settings_returns_what_the_command_returns(
    app_environment: dict[str, str],
) -> None:
    del app_environment
    assert run_command_with_settings(lambda settings: COMMAND_RESULT) == COMMAND_RESULT


def test_run_command_with_settings_converts_contract_errors_into_exit_codes(
    app_environment: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    del app_environment

    def fail_with_ingest_error(settings: Settings) -> int:
        raise IngestError("색인 실패")

    assert run_command_with_settings(fail_with_ingest_error) == EXIT_PROCESSING_FAILED
    assert "오류(ingest_failed): 색인 실패" in capsys.readouterr().err


def test_run_command_with_settings_reports_bad_environment_as_invalid_input(
    app_environment: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    del app_environment
    monkeypatch.setenv("RETRIEVAL_K", "not-a-number")

    def fail_if_called(settings: Settings) -> int:
        raise AssertionError("설정이 틀리면 명령을 부르지 않는다")

    assert run_command_with_settings(fail_if_called) == EXIT_INVALID_INPUT
    assert "RETRIEVAL_K" in capsys.readouterr().err
