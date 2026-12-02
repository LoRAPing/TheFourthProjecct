import pytest

from kant4.app.cli.console import write_error_line, write_output_line


def test_write_output_line_writes_the_text_and_a_newline_to_stdout(
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_output_line("결과")
    captured = capsys.readouterr()
    assert captured.out == "결과\n"
    assert captured.err == ""


def test_write_error_line_writes_the_text_and_a_newline_to_stderr(
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_error_line("오류")
    captured = capsys.readouterr()
    assert captured.err == "오류\n"
    assert captured.out == ""
