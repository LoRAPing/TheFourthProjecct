import pytest

from kant4.app.cli.arguments import CliUsageError
from kant4.app.cli.ask_question_command import (
    build_query_request,
    find_response_exit_code,
    parse_ask_arguments,
    run_ask_question_command,
)
from kant4.app.cli.exit_codes import (
    EXIT_INVALID_INPUT,
    EXIT_PROCESSING_FAILED,
    EXIT_SUCCESS,
)
from kant4.model_client.transports import FakeChatTransport
from kant4.shared_model.types import (
    AnswerStatus,
    ErrorCode,
    ModelRole,
    QueryResponse,
    RetrievalMode,
)
from kant4.util import Settings
from tests.app.builders import (
    NO_CONTEXT_ENVIRONMENT,
    OVER_LIMIT_QUESTION,
    UNIQUE_QUESTION,
    UNIQUE_QUESTION_WORD,
    build_stub_response,
    install_chat_transport,
    prepare_indexed_settings,
)
from tests.model_client.failing_transports import TimeoutChatTransport
from tests.rag.builders import SAMPLE_QUESTION, build_json_reply


def read_response(captured_output: str) -> QueryResponse:
    return QueryResponse.model_validate_json(captured_output)


def test_parse_ask_arguments_reads_question_and_optional_mode() -> None:
    arguments = parse_ask_arguments([SAMPLE_QUESTION, "--mode", "naive"])
    assert arguments.question == SAMPLE_QUESTION
    assert arguments.mode == "naive"
    assert parse_ask_arguments([SAMPLE_QUESTION]).mode is None


def test_build_query_request_converts_mode_text_to_retrieval_mode() -> None:
    request = build_query_request(
        parse_ask_arguments([SAMPLE_QUESTION, "--mode", "hybrid"])
    )
    assert request.question == SAMPLE_QUESTION
    assert request.retrieval_mode is RetrievalMode.HYBRID
    assert (
        build_query_request(parse_ask_arguments([SAMPLE_QUESTION])).retrieval_mode
        is None
    )


@pytest.mark.parametrize("question", ["", "   "])
def test_build_query_request_rejects_blank_question(question: str) -> None:
    with pytest.raises(CliUsageError, match="빈 질문"):
        build_query_request(parse_ask_arguments([question]))


def test_build_query_request_rejects_long_question_without_echoing_it() -> None:
    with pytest.raises(CliUsageError) as raised:
        build_query_request(parse_ask_arguments(["가" * 501]))
    assert "500" in str(raised.value)
    assert "가가가" not in str(raised.value)


@pytest.mark.parametrize(
    ("response", "expected_exit_code"),
    [
        (build_stub_response(AnswerStatus.ANSWERED), EXIT_SUCCESS),
        (build_stub_response(AnswerStatus.ABSTAINED), EXIT_SUCCESS),
        (build_stub_response(AnswerStatus.NEEDS_CLARIFICATION), EXIT_SUCCESS),
        (
            build_stub_response(AnswerStatus.ERROR, ErrorCode.INVALID_INPUT),
            EXIT_INVALID_INPUT,
        ),
        (
            build_stub_response(AnswerStatus.ERROR, ErrorCode.INDEX_NOT_READY),
            EXIT_PROCESSING_FAILED,
        ),
        (
            build_stub_response(AnswerStatus.ERROR, ErrorCode.MODEL_TIMEOUT),
            EXIT_PROCESSING_FAILED,
        ),
        (
            build_stub_response(AnswerStatus.ERROR, ErrorCode.INTERNAL),
            EXIT_PROCESSING_FAILED,
        ),
    ],
)
def test_find_response_exit_code_maps_status_and_error_code(
    response: QueryResponse, expected_exit_code: int
) -> None:
    assert find_response_exit_code(response) == expected_exit_code


def test_run_ask_question_command_prints_the_answer_json_and_exits_0(
    indexed_settings: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    assert run_ask_question_command([SAMPLE_QUESTION]) == EXIT_SUCCESS
    response = read_response(capsys.readouterr().out)
    assert response.status is AnswerStatus.ANSWERED
    assert response.citations
    assert response.meta.retrieval_mode is RetrievalMode.HYBRID
    assert (
        response.meta.model_name == indexed_settings.generation.base.endpoint.model_name
    )
    assert response.meta.model_role is ModelRole.BASE
    assert response.meta.prompt_version


@pytest.mark.parametrize("mode", list(RetrievalMode))
def test_run_ask_question_command_uses_the_requested_mode(
    indexed_settings: Settings, capsys: pytest.CaptureFixture[str], mode: RetrievalMode
) -> None:
    del indexed_settings
    capsys.readouterr()
    assert (
        run_ask_question_command([SAMPLE_QUESTION, "--mode", mode.value])
        == EXIT_SUCCESS
    )
    assert read_response(capsys.readouterr().out).meta.retrieval_mode is mode


def test_run_ask_question_command_prints_abstained_with_exit_0_when_no_context_fits(
    app_environment: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    transport = FakeChatTransport(replies=[build_json_reply()])
    install_chat_transport(monkeypatch, transport)
    prepare_indexed_settings(monkeypatch, {**app_environment, **NO_CONTEXT_ENVIRONMENT})
    capsys.readouterr()
    assert run_ask_question_command([SAMPLE_QUESTION]) == EXIT_SUCCESS
    assert read_response(capsys.readouterr().out).status is AnswerStatus.ABSTAINED
    assert transport.received_requests == []


def test_run_ask_question_command_exits_2_for_question_over_embedder_limit(
    indexed_settings: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    del indexed_settings
    capsys.readouterr()
    assert run_ask_question_command([OVER_LIMIT_QUESTION]) == EXIT_INVALID_INPUT
    response = read_response(capsys.readouterr().out)
    assert response.error_code is ErrorCode.INVALID_INPUT


def test_run_ask_question_command_exits_1_and_prints_error_json_when_model_times_out(
    indexed_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    del indexed_settings
    install_chat_transport(monkeypatch, TimeoutChatTransport())
    capsys.readouterr()
    assert run_ask_question_command([SAMPLE_QUESTION]) == EXIT_PROCESSING_FAILED
    response = read_response(capsys.readouterr().out)
    assert response.error_code is ErrorCode.MODEL_TIMEOUT


def test_run_ask_question_command_exits_1_without_output_when_index_is_missing(
    app_settings: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    del app_settings
    assert run_ask_question_command([SAMPLE_QUESTION]) == EXIT_PROCESSING_FAILED
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "색인이 없다" in captured.err
    assert "python -m kant4.app.cli index" in captured.err


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param([], id="missing-question"),
        pytest.param([SAMPLE_QUESTION, "--mode", "unknown"], id="unknown-mode"),
        pytest.param([SAMPLE_QUESTION, "--other"], id="unknown-option"),
        pytest.param([SAMPLE_QUESTION, "두번째 질문"], id="two-questions"),
        pytest.param([""], id="empty-question"),
        pytest.param(["가" * 501], id="over-500-characters"),
    ],
)
def test_run_ask_question_command_rejects_wrong_arguments_with_exit_code_2(
    indexed_settings: Settings,
    arguments: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    del indexed_settings
    capsys.readouterr()
    assert run_ask_question_command(arguments) == EXIT_INVALID_INPUT
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err


def test_run_ask_question_command_does_not_print_the_question_on_invalid_question(
    capsys: pytest.CaptureFixture[str],
) -> None:
    long_question = UNIQUE_QUESTION_WORD * 100
    assert run_ask_question_command([long_question]) == EXIT_INVALID_INPUT
    assert UNIQUE_QUESTION_WORD not in capsys.readouterr().err


def test_run_ask_question_command_keeps_question_text_out_of_the_logs(
    indexed_settings: Settings,
    capsys: pytest.CaptureFixture[str],
) -> None:
    del indexed_settings
    capsys.readouterr()
    assert run_ask_question_command([UNIQUE_QUESTION]) == EXIT_SUCCESS
    captured = capsys.readouterr()
    assert UNIQUE_QUESTION_WORD not in captured.err


def test_run_ask_question_command_exits_2_for_broken_settings(
    app_environment: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    del app_environment
    monkeypatch.setenv("RETRIEVAL_MODE", "not-a-mode")
    assert run_ask_question_command([SAMPLE_QUESTION]) == EXIT_INVALID_INPUT
    assert "RETRIEVAL_MODE" in capsys.readouterr().err
