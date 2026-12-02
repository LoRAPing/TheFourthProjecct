import argparse
import asyncio
from collections.abc import Sequence

from pydantic import ValidationError

from kant4.app.cli.arguments import (
    CLI_PROGRAM_NAME,
    CliUsageError,
    CommandArgumentParser,
    report_usage_error,
)
from kant4.app.cli.console import write_error_line, write_output_line
from kant4.app.cli.execution import run_command_with_settings
from kant4.app.cli.exit_codes import (
    EXIT_INVALID_INPUT,
    EXIT_PROCESSING_FAILED,
    EXIT_SUCCESS,
)
from kant4.app.request_context import RequestContextFactory
from kant4.app.service_loader import load_answering_services
from kant4.observability import create_trace_recorder
from kant4.shared_model.types import (
    AnswerStatus,
    ErrorCode,
    QueryRequest,
    QueryResponse,
    RetrievalMode,
)
from kant4.util import Settings

JSON_INDENT = 2


class AskArguments(argparse.Namespace):
    question: str
    mode: str | None


def build_ask_parser() -> CommandArgumentParser:
    parser = CommandArgumentParser(
        prog=f"{CLI_PROGRAM_NAME} ask",
        description="색인을 읽어 질문 한 건에 답하고 응답 JSON 을 출력한다",
    )
    parser.add_argument("question", help="질문 (500자 이하)")
    parser.add_argument(
        "--mode",
        choices=[mode.value for mode in RetrievalMode],
        help="검색 방식 (없으면 설정의 기본값)",
    )
    return parser


def parse_ask_arguments(arguments: Sequence[str]) -> AskArguments:
    return build_ask_parser().parse_args(arguments, namespace=AskArguments())


def summarize_validation_error(error: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in detail['loc'])}: {detail['msg']}"
        for detail in error.errors(include_input=False, include_url=False)
    )


def build_query_request(arguments: AskArguments) -> QueryRequest:
    retrieval_mode = None if arguments.mode is None else RetrievalMode(arguments.mode)
    try:
        return QueryRequest(question=arguments.question, retrieval_mode=retrieval_mode)
    except ValidationError as error:
        raise CliUsageError(
            f"질문이 올바르지 않다: {summarize_validation_error(error)}"
        ) from error


def find_response_exit_code(response: QueryResponse) -> int:
    if response.status is not AnswerStatus.ERROR:
        return EXIT_SUCCESS
    if response.error_code is ErrorCode.INVALID_INPUT:
        return EXIT_INVALID_INPUT
    return EXIT_PROCESSING_FAILED


async def answer_question_with_loaded_services(
    settings: Settings, request: QueryRequest
) -> int:
    services = load_answering_services(settings)
    if services is None:
        write_error_line(
            f"색인이 없다: {settings.index.name}. "
            "먼저 python -m kant4.app.cli index 를 실행한다"
        )
        return EXIT_PROCESSING_FAILED
    context_factory = RequestContextFactory(create_trace_recorder(settings))
    context = context_factory.open_request_context(request.question)
    result = await services.answer_service.answer_question(request, context)
    write_output_line(result.response.model_dump_json(indent=JSON_INDENT))
    return find_response_exit_code(result.response)


def run_ask_question_command(arguments: Sequence[str]) -> int:
    try:
        request = build_query_request(parse_ask_arguments(arguments))
    except CliUsageError as error:
        return report_usage_error(error)

    def ask_question(settings: Settings) -> int:
        return asyncio.run(answer_question_with_loaded_services(settings, request))

    return run_command_with_settings(ask_question)
