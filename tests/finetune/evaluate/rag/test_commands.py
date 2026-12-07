from pathlib import Path

import pytest

from kant4.finetune.evaluate.rag.command_output import EXIT_FAILED, EXIT_SUCCESS
from kant4.finetune.evaluate.rag.compare_runner import (
    parse_compare_arguments,
    run_compare_command,
)
from kant4.finetune.evaluate.rag.evaluation_types import MetricName, RunLabel
from kant4.finetune.evaluate.rag.run_comparison import (
    COMPARISON_FILE_NAME,
    COMPARISON_SUMMARY_FILE_NAME,
)
from kant4.finetune.evaluate.rag.run_report import RESULTS_FILE_NAME, write_run_files
from kant4.finetune.evaluate.rag.runner import (
    DEFAULT_OUTPUT_DIRECTORY,
    parse_run_arguments,
)
from tests.finetune.evaluate.rag.run_builders import build_run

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
