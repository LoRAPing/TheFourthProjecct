from pathlib import Path
from typing import NoReturn

import pytest

from kant4.finetune.evaluate.rag import runner
from kant4.finetune.evaluate.rag.command_output import EXIT_FAILED, EXIT_SUCCESS
from kant4.finetune.evaluate.rag.compare_runner import (
    parse_compare_arguments,
    run_compare_command,
)
from kant4.finetune.evaluate.rag.evaluation_types import (
    EvaluationItem,
    EvaluationSplit,
    MetricName,
    RunLabel,
)
from kant4.finetune.evaluate.rag.run_comparison import (
    COMPARISON_FILE_NAME,
    COMPARISON_SUMMARY_FILE_NAME,
)
from kant4.finetune.evaluate.rag.run_report import RESULTS_FILE_NAME, write_run_files
from kant4.finetune.evaluate.rag.runner import (
    DEFAULT_OUTPUT_DIRECTORY,
    build_run_identity,
    parse_run_arguments,
    run_evaluation_command,
)
from kant4.util import Settings, load_evaluation_settings, load_settings
from tests.finetune.evaluate.rag.builders import build_item
from tests.finetune.evaluate.rag.run_builders import CREATED_AT, build_run

VALUES = {"1": {MetricName.FAITHFULNESS: 1.0, MetricName.QUALITY: 4.0}}


def test_parse_run_arguments_defaults_to_dev_run_without_final_test() -> None:
    arguments = parse_run_arguments(["--label", "base", "--dataset", "dev.jsonl"])

    assert arguments.label == "base"
    assert arguments.dataset == Path("dev.jsonl")
    assert arguments.final_test is False
    assert arguments.run_name is None
    assert arguments.output_dir == DEFAULT_OUTPUT_DIRECTORY
    assert DEFAULT_OUTPUT_DIRECTORY == Path("artifacts/finetune/evaluate")


def test_parse_run_arguments_reads_final_test_flag_and_run_name() -> None:
    arguments = parse_run_arguments(
        [
            "--label",
            "tuned",
            "--dataset",
            "test.jsonl",
            "--final-test",
            "--run-name",
            "tuned-final",
        ]
    )

    assert arguments.final_test is True
    assert arguments.run_name == "tuned-final"


def test_parse_run_arguments_rejects_unknown_label() -> None:
    with pytest.raises(SystemExit):
        parse_run_arguments(["--label", "other", "--dataset", "dev.jsonl"])


def test_parse_compare_arguments_reads_both_result_paths() -> None:
    arguments = parse_compare_arguments(
        ["--base", "a/results.json", "--tuned", "b/results.json"]
    )

    assert arguments.base == Path("a/results.json")
    assert arguments.tuned == Path("b/results.json")
    assert arguments.name is None


def test_run_compare_command_writes_comparison_files(tmp_path: Path) -> None:
    base_directory = write_run_files(build_run(RunLabel.BASE, VALUES), tmp_path)
    tuned_directory = write_run_files(build_run(RunLabel.TUNED, VALUES), tmp_path)
    output_directory = tmp_path / "out"

    exit_code = run_compare_command(
        [
            "--base",
            str(base_directory / RESULTS_FILE_NAME),
            "--tuned",
            str(tuned_directory / RESULTS_FILE_NAME),
            "--output-dir",
            str(output_directory),
            "--name",
            "compare-dev",
        ]
    )

    assert exit_code == EXIT_SUCCESS
    assert (output_directory / "compare-dev" / COMPARISON_FILE_NAME).is_file()
    assert (output_directory / "compare-dev" / COMPARISON_SUMMARY_FILE_NAME).is_file()


def write_base_and_tuned_result_files(tmp_path: Path) -> tuple[Path, Path]:
    base_directory = write_run_files(build_run(RunLabel.BASE, VALUES), tmp_path)
    tuned_directory = write_run_files(build_run(RunLabel.TUNED, VALUES), tmp_path)
    return base_directory / RESULTS_FILE_NAME, tuned_directory / RESULTS_FILE_NAME


def test_run_compare_command_names_default_directory_with_date_and_time(
    tmp_path: Path,
) -> None:
    base_file, tuned_file = write_base_and_tuned_result_files(tmp_path)
    output_directory = tmp_path / "out"

    exit_code = run_compare_command(
        [
            "--base",
            str(base_file),
            "--tuned",
            str(tuned_file),
            "--output-dir",
            str(output_directory),
        ]
    )

    assert exit_code == EXIT_SUCCESS
    default_directory = output_directory / "compare-dev-20261207-093000"
    assert (default_directory / COMPARISON_FILE_NAME).is_file()


def test_run_compare_command_fails_without_overwriting_existing_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base_file, tuned_file = write_base_and_tuned_result_files(tmp_path)
    existing_directory = tmp_path / "out" / "compare-dev"
    existing_directory.mkdir(parents=True)
    old_file = existing_directory / COMPARISON_FILE_NAME
    old_file.write_text("old comparison", encoding="utf-8")

    exit_code = run_compare_command(
        [
            "--base",
            str(base_file),
            "--tuned",
            str(tuned_file),
            "--output-dir",
            str(tmp_path / "out"),
            "--name",
            "compare-dev",
        ]
    )

    assert exit_code == EXIT_FAILED
    error_text = capsys.readouterr().err
    assert error_text.startswith("비교 실패: ")
    assert str(existing_directory) in error_text
    assert "--name" in error_text
    assert old_file.read_text(encoding="utf-8") == "old comparison"


def refuse_expensive_step(*arguments: object, **keyword_arguments: object) -> NoReturn:
    raise AssertionError("결과 폴더가 있으면 답변 수집과 평가를 시작하면 안 된다")


def skip_logging_setup(settings: Settings) -> None:
    return None


def load_one_evaluation_item(
    path: Path, split: EvaluationSplit
) -> list[EvaluationItem]:
    return [build_item("1")]


def replace_runner_setup_with_fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "load_settings", lambda: load_settings({}))
    monkeypatch.setattr(
        runner, "load_evaluation_settings", lambda: load_evaluation_settings({})
    )
    monkeypatch.setattr(runner, "configure_logging", skip_logging_setup)
    monkeypatch.setattr(runner, "close_rag_resources", lambda: None)
    monkeypatch.setattr(runner, "load_evaluation_items", load_one_evaluation_item)
    for step_name in (
        "create_relevancy_embedder",
        "create_answer_evaluator",
        "load_answer_service",
        "create_trace_recorder",
        "run_evaluation",
    ):
        monkeypatch.setattr(runner, step_name, refuse_expensive_step)


def test_run_evaluation_command_fails_before_evaluating_when_directory_exists(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    replace_runner_setup_with_fakes(monkeypatch)
    existing_directory = tmp_path / "base-dev-fixed"
    existing_directory.mkdir()
    old_file = existing_directory / RESULTS_FILE_NAME
    old_file.write_text("old results", encoding="utf-8")

    exit_code = run_evaluation_command(
        [
            "--label",
            "base",
            "--dataset",
            "dev.jsonl",
            "--run-name",
            "base-dev-fixed",
            "--output-dir",
            str(tmp_path),
        ]
    )

    assert exit_code == EXIT_FAILED
    error_text = capsys.readouterr().err
    assert error_text.startswith("평가 실패: ")
    assert str(existing_directory) in error_text
    assert "--run-name" in error_text
    assert old_file.read_text(encoding="utf-8") == "old results"


def test_build_run_identity_uses_timestamped_default_name() -> None:
    arguments = parse_run_arguments(["--label", "tuned", "--dataset", "dev.jsonl"])

    identity = build_run_identity(arguments, CREATED_AT)

    assert identity.run_name == "tuned-dev-20261207-093000"
    assert identity.run_label is RunLabel.TUNED
    assert identity.split is EvaluationSplit.DEV
    assert identity.created_at == CREATED_AT


def test_build_run_identity_prefers_given_run_name() -> None:
    arguments = parse_run_arguments(
        [
            "--label",
            "base",
            "--dataset",
            "test.jsonl",
            "--final-test",
            "--run-name",
            "base-final",
        ]
    )

    identity = build_run_identity(arguments, CREATED_AT)

    assert identity.run_name == "base-final"
    assert identity.split is EvaluationSplit.TEST


def test_run_compare_command_fails_for_missing_result_file(tmp_path: Path) -> None:
    exit_code = run_compare_command(
        [
            "--base",
            str(tmp_path / "missing-base.json"),
            "--tuned",
            str(tmp_path / "missing-tuned.json"),
            "--output-dir",
            str(tmp_path),
        ]
    )

    assert exit_code == EXIT_FAILED
