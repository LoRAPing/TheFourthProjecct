import argparse
from collections.abc import Sequence

from kant4.app.cli.arguments import (
    CLI_PROGRAM_NAME,
    CliUsageError,
    CommandArgumentParser,
    report_usage_error,
)
from kant4.app.cli.console import write_output_line
from kant4.app.cli.execution import run_command_with_settings
from kant4.app.cli.exit_codes import EXIT_SUCCESS
from kant4.rag.assembly import create_indexer
from kant4.shared_model.types import IndexBuildRequest, IndexManifest, IndexProgress
from kant4.util import Settings


class IndexArguments(argparse.Namespace):
    rebuild: bool


def build_index_parser() -> CommandArgumentParser:
    parser = CommandArgumentParser(
        prog=f"{CLI_PROGRAM_NAME} index",
        description="설정의 문서 폴더를 읽어 색인을 만든다",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="같은 이름의 색인이 있어도 다시 만든다",
    )
    return parser


def parse_index_arguments(arguments: Sequence[str]) -> IndexArguments:
    return build_index_parser().parse_args(arguments, namespace=IndexArguments())


def write_index_progress(progress: IndexProgress) -> None:
    write_output_line(f"  [{progress.stage}] {progress.done}/{progress.total}")


def write_index_summary(manifest: IndexManifest) -> None:
    write_output_line(
        f"색인 완료: index={manifest.index_name} "
        f"documents={manifest.document_count} "
        f"chunks={manifest.chunk_count} "
        f"failures={len(manifest.failures)}"
    )
    write_output_line(f"embedder_id={manifest.embedder_id}")
    for failure in manifest.failures:
        write_output_line(
            f"  ! 실패 {failure.doc_id} [{failure.stage}] {failure.reason}"
        )


def build_index_from_settings(settings: Settings, rebuild: bool) -> int:
    write_output_line(
        f"색인 시작: index={settings.index.name} "
        f"documents_dir={settings.index.documents_directory}"
    )
    manifest = create_indexer(settings).build_index(
        IndexBuildRequest(
            documents_dir=settings.index.documents_directory,
            index_name=settings.index.name,
            rebuild=rebuild,
        ),
        write_index_progress,
    )
    write_index_summary(manifest)
    return EXIT_SUCCESS


def run_build_index_command(arguments: Sequence[str]) -> int:
    try:
        index_arguments = parse_index_arguments(arguments)
    except CliUsageError as error:
        return report_usage_error(error)

    def build_index(settings: Settings) -> int:
        return build_index_from_settings(settings, index_arguments.rebuild)

    return run_command_with_settings(build_index)
