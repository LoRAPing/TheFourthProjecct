import argparse
from collections.abc import Sequence
from pathlib import Path

from kant4.app.cli.arguments import (
    CLI_PROGRAM_NAME,
    CliUsageError,
    CommandArgumentParser,
    report_usage_error,
)
from kant4.finetune.dataset.make_target_dataset.make_target_dataset import (
    DEFAULT_INPUT_PATH,
    DEFAULT_OUTPUT_PATH,
    DEFAULT_TARGET_IDS_PATH,
    build_target_dataset,
)


class TargetDatasetArguments(argparse.Namespace):
    input: Path
    output: Path
    ids: Path


def build_target_dataset_parser() -> CommandArgumentParser:
    parser = CommandArgumentParser(
        prog=f"{CLI_PROGRAM_NAME} make-target-dataset",
        description=(
            "FinDartBench 원본에서 대상 질문 id 목록에 있는 행만 남긴 jsonl 을 만든다."
        ),
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--ids", type=Path, default=DEFAULT_TARGET_IDS_PATH)
    return parser


def parse_target_dataset_arguments(
    arguments: Sequence[str],
) -> TargetDatasetArguments:
    return build_target_dataset_parser().parse_args(
        arguments, namespace=TargetDatasetArguments()
    )


def run_make_target_dataset_command(arguments: Sequence[str]) -> int:
    try:
        target_dataset_arguments = parse_target_dataset_arguments(arguments)
    except CliUsageError as error:
        return report_usage_error(error)
    return build_target_dataset(
        target_dataset_arguments.input,
        target_dataset_arguments.output,
        target_dataset_arguments.ids,
    )
