import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from kant4.finetune.evaluate.rag.command_output import (
    EXIT_FAILED,
    EXIT_SUCCESS,
    write_error_line,
    write_output_line,
)
from kant4.finetune.evaluate.rag.errors import EvaluationError
from kant4.finetune.evaluate.rag.run_comparison import (
    compare_runs,
    write_comparison_files,
)
from kant4.finetune.evaluate.rag.run_report import read_run_file

DEFAULT_OUTPUT_DIRECTORY = Path("artifacts/finetune/evaluate")
COMPARISON_NAME_PREFIX = "compare"


class CompareArguments(argparse.Namespace):
    base: Path
    tuned: Path
    output_dir: Path
    name: str | None


def build_compare_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m kant4.finetune.evaluate.rag.compare_runner",
        description="base 와 tuned 평가 결과(results.json)를 지표별로 비교한다",
    )
    parser.add_argument("--base", type=Path, required=True, help="base 의 results.json")
    parser.add_argument(
        "--tuned", type=Path, required=True, help="tuned 의 results.json"
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    parser.add_argument("--name", default=None)
    return parser


def parse_compare_arguments(arguments: Sequence[str]) -> CompareArguments:
    return build_compare_parser().parse_args(arguments, namespace=CompareArguments())


def run_compare_command(argument_list: Sequence[str]) -> int:
    arguments = parse_compare_arguments(argument_list)
    try:
        base_run = read_run_file(arguments.base)
        tuned_run = read_run_file(arguments.tuned)
        comparison = compare_runs(base_run, tuned_run)
        comparison_name = arguments.name or (
            f"{COMPARISON_NAME_PREFIX}-{base_run.meta.split.value}"
            f"-{tuned_run.meta.created_at.strftime('%Y%m%d')}"
        )
        comparison_directory = write_comparison_files(
            comparison, arguments.output_dir, comparison_name
        )
    except (EvaluationError, OSError) as error:
        write_error_line(f"비교 실패: {error}")
        return EXIT_FAILED
    write_output_line(f"비교 결과를 썼다: {comparison_directory}")
    return EXIT_SUCCESS


if __name__ == "__main__":
    raise SystemExit(run_compare_command(sys.argv[1:]))
