import argparse
import asyncio
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from kant4.finetune.evaluate.rag.answer_collection import AnswerCollector
from kant4.finetune.evaluate.rag.command_output import (
    EXIT_FAILED,
    EXIT_SUCCESS,
    write_error_line,
    write_output_line,
)
from kant4.finetune.evaluate.rag.dataset import load_evaluation_items
from kant4.finetune.evaluate.rag.errors import EvaluationError, EvaluationSetupError
from kant4.finetune.evaluate.rag.evaluation_run import run_evaluation
from kant4.finetune.evaluate.rag.evaluation_types import (
    EvaluationItem,
    EvaluationSplit,
    RunLabel,
)
from kant4.finetune.evaluate.rag.evaluator_factory import create_answer_evaluator
from kant4.finetune.evaluate.rag.run_report import (
    RUN_NAME_OPTION,
    check_output_directory_absent,
    write_run_files,
)
from kant4.finetune.evaluate.rag.run_setup import (
    RunIdentity,
    build_default_run_name,
    build_run_meta,
    check_session_store_ready,
    find_generation_role,
)
from kant4.model_client.factory import create_embedder
from kant4.observability import create_trace_recorder
from kant4.rag.assembly import (
    close_rag_resources,
    create_answer_service,
    create_indexer,
    create_retriever,
)
from kant4.shared_model.errors import ContractError
from kant4.shared_model.interfaces import AnswerService, Embedder
from kant4.util import (
    EvaluationSettings,
    RagasExtraMetric,
    Settings,
    SettingsError,
    configure_logging,
    load_evaluation_settings,
    load_settings,
)

DEFAULT_OUTPUT_DIRECTORY = Path("artifacts/finetune/evaluate")


class RunArguments(argparse.Namespace):
    label: str
    dataset: Path
    final_test: bool
    run_name: str | None
    output_dir: Path


def build_run_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m kant4.finetune.evaluate.rag.runner",
        description="RAG 서비스를 문항마다 호출해 답변 품질을 채점한다",
    )
    parser.add_argument(
        "--label", choices=[label.value for label in RunLabel], required=True
    )
    parser.add_argument("--dataset", type=Path, required=True, help="V5 jsonl 경로")
    parser.add_argument(
        "--final-test",
        action="store_true",
        help="최종평가 test.jsonl 을 읽는다. 없으면 dev 만 허용한다",
    )
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    return parser


def parse_run_arguments(arguments: Sequence[str]) -> RunArguments:
    return build_run_parser().parse_args(arguments, namespace=RunArguments())


def load_answer_service(settings: Settings, label: RunLabel) -> AnswerService:
    manifest = create_indexer(settings).get_manifest(settings.index.name)
    if manifest is None:
        raise EvaluationSetupError(
            f"색인이 없다: {settings.index.name}. "
            "먼저 python -m kant4.app.cli index 를 실행한다"
        )
    retriever = create_retriever(settings, manifest)
    return create_answer_service(settings, retriever, find_generation_role(label))


def create_relevancy_embedder(
    settings: Settings, evaluation_settings: EvaluationSettings
) -> Embedder | None:
    if RagasExtraMetric.ANSWER_RELEVANCY not in evaluation_settings.ragas_extra:
        return None
    return create_embedder(settings)


def build_run_identity(arguments: RunArguments, created_at: datetime) -> RunIdentity:
    label = RunLabel(arguments.label)
    split = EvaluationSplit.TEST if arguments.final_test else EvaluationSplit.DEV
    return RunIdentity(
        run_name=arguments.run_name or build_default_run_name(label, split, created_at),
        run_label=label,
        split=split,
        dataset_path=arguments.dataset,
        created_at=created_at,
    )


async def evaluate_and_write(
    arguments: RunArguments,
    settings: Settings,
    evaluation_settings: EvaluationSettings,
    items: list[EvaluationItem],
) -> Path:
    identity = build_run_identity(arguments, datetime.now(UTC))
    check_output_directory_absent(
        arguments.output_dir / identity.run_name, RUN_NAME_OPTION
    )
    evaluator = create_answer_evaluator(
        evaluation_settings, create_relevancy_embedder(settings, evaluation_settings)
    )
    collector = AnswerCollector(
        load_answer_service(settings, identity.run_label),
        create_trace_recorder(settings),
    )
    meta = build_run_meta(
        identity,
        len(items),
        settings,
        evaluation_settings,
        evaluator.extra_metric_names,
    )
    run = await run_evaluation(
        items, collector, evaluator, meta, evaluation_settings.max_concurrency
    )
    return write_run_files(run, arguments.output_dir)


def run_evaluation_command(argument_list: Sequence[str]) -> int:
    arguments = parse_run_arguments(argument_list)
    split = EvaluationSplit.TEST if arguments.final_test else EvaluationSplit.DEV
    try:
        settings = load_settings()
        evaluation_settings = load_evaluation_settings()
        configure_logging(settings)
        items = load_evaluation_items(arguments.dataset, split)
        check_session_store_ready(settings, items)
        run_directory = asyncio.run(
            evaluate_and_write(arguments, settings, evaluation_settings, items)
        )
    except (SettingsError, EvaluationError, ContractError, OSError) as error:
        write_error_line(f"평가 실패: {error}")
        return EXIT_FAILED
    finally:
        close_rag_resources()
    write_output_line(f"평가 결과를 썼다: {run_directory}")
    return EXIT_SUCCESS


if __name__ == "__main__":
    raise SystemExit(run_evaluation_command(sys.argv[1:]))
