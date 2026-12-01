import logging

import pytest

from kant4.rag.indexing import (
    QdrantChunkPayloadError,
    QdrantChunksNotWrittenError,
    QdrantChunkWriteError,
    QdrantClientCreationError,
    QdrantIndexCollectionMissingError,
    QdrantIndexDeleteError,
    QdrantKeywordIndexLoadError,
    QdrantManifestPayloadError,
    QdrantManifestReadError,
    QdrantManifestWriteError,
    QdrantVectorSearchError,
)
from kant4.rag.indexing.errors import (
    CAUSE_MESSAGE_LIMIT,
    build_failure_message,
    build_logged_error,
    describe_cause,
    wrap_qdrant_errors,
)
from kant4.shared_model.errors import (
    ContractError,
    IndexNotReadyError,
    IngestError,
    RetrievalError,
)
from kant4.shared_model.types import ErrorCode

ACTION_NAME = "write_qdrant_chunks"
INDEX_NAME = "sample-index"

ERROR_TYPES_BY_CONTRACT_TYPE: list[tuple[type[ContractError], type[ContractError]]] = [
    (QdrantClientCreationError, IndexNotReadyError),
    (QdrantIndexDeleteError, IngestError),
    (QdrantChunkWriteError, IngestError),
    (QdrantManifestWriteError, IngestError),
    (QdrantChunksNotWrittenError, IngestError),
    (QdrantManifestReadError, IndexNotReadyError),
    (QdrantManifestPayloadError, IndexNotReadyError),
    (QdrantIndexCollectionMissingError, IndexNotReadyError),
    (QdrantVectorSearchError, RetrievalError),
    (QdrantKeywordIndexLoadError, RetrievalError),
    (QdrantChunkPayloadError, RetrievalError),
]


@pytest.mark.parametrize(("error_type", "contract_type"), ERROR_TYPES_BY_CONTRACT_TYPE)
def test_named_errors_derive_from_the_contract_error_that_maps_to_http(
    error_type: type[ContractError], contract_type: type[ContractError]
) -> None:
    assert issubclass(error_type, contract_type)
    assert error_type.code is contract_type.code


@pytest.mark.parametrize(
    ("error_type", "expected_code"),
    [
        (QdrantVectorSearchError, ErrorCode.RETRIEVAL_FAILED),
        (QdrantManifestReadError, ErrorCode.INDEX_NOT_READY),
        (QdrantChunkWriteError, ErrorCode.INGEST_FAILED),
    ],
)
def test_named_errors_keep_the_error_code_of_their_contract_error(
    error_type: type[ContractError], expected_code: ErrorCode
) -> None:
    assert error_type("메시지").code is expected_code


def test_wrap_qdrant_errors_passes_through_when_nothing_fails() -> None:
    executed_steps: list[str] = []
    with wrap_qdrant_errors(QdrantChunkWriteError, ACTION_NAME, INDEX_NAME):
        executed_steps.append("done")
    assert executed_steps == ["done"]


def test_wrap_qdrant_errors_translates_library_error_and_keeps_the_cause() -> None:
    library_error = RuntimeError("qdrant exploded")
    with (
        pytest.raises(QdrantChunkWriteError) as raised,
        wrap_qdrant_errors(QdrantChunkWriteError, ACTION_NAME, INDEX_NAME),
    ):
        raise library_error
    assert raised.value.__cause__ is library_error


def test_wrap_qdrant_errors_message_names_action_index_and_next_place_to_look() -> None:
    with (
        pytest.raises(QdrantChunkWriteError) as raised,
        wrap_qdrant_errors(QdrantChunkWriteError, ACTION_NAME, INDEX_NAME),
    ):
        raise OSError("connection refused")
    assert ACTION_NAME in raised.value.message
    assert INDEX_NAME in raised.value.message
    assert "QDRANT_URL" in raised.value.message
    assert "connection refused" not in raised.value.message


def test_wrap_qdrant_errors_leaves_contract_errors_untouched_and_unlogged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    contract_error = IngestError("이미 계약 오류")
    caplog.set_level(logging.WARNING)
    with (
        pytest.raises(IngestError) as raised,
        wrap_qdrant_errors(QdrantVectorSearchError, ACTION_NAME, INDEX_NAME),
    ):
        raise contract_error
    assert raised.value is contract_error
    assert caplog.records == []


def test_wrap_qdrant_errors_does_not_swallow_keyboard_interrupt() -> None:
    with (
        pytest.raises(KeyboardInterrupt),
        wrap_qdrant_errors(QdrantChunkWriteError, ACTION_NAME, INDEX_NAME),
    ):
        raise KeyboardInterrupt


def test_wrap_qdrant_errors_logs_a_warning_with_action_error_and_index(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    with (
        pytest.raises(QdrantChunkWriteError),
        wrap_qdrant_errors(QdrantChunkWriteError, ACTION_NAME, INDEX_NAME),
    ):
        raise OSError("connection refused")
    assert [record.levelno for record in caplog.records] == [logging.WARNING]
    message = caplog.records[0].getMessage()
    assert f"action={ACTION_NAME}" in message
    assert "error=QdrantChunkWriteError" in message
    assert f"index={INDEX_NAME}" in message
    assert "cause=OSError: connection refused" in message


def test_wrap_qdrant_errors_logs_a_placeholder_when_there_is_no_index(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    with (
        pytest.raises(QdrantClientCreationError),
        wrap_qdrant_errors(QdrantClientCreationError, "create_qdrant_client", None),
    ):
        raise ValueError("bad url")
    assert "index=-" in caplog.records[0].getMessage()


def test_build_failure_message_omits_the_index_part_without_an_index() -> None:
    assert "index=" not in build_failure_message(ACTION_NAME, None)
    assert f"index={INDEX_NAME}" in build_failure_message(ACTION_NAME, INDEX_NAME)


def test_build_logged_error_returns_the_error_and_logs_it_without_a_cause(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    error = build_logged_error(
        QdrantIndexCollectionMissingError, ACTION_NAME, INDEX_NAME, "색인이 없다"
    )
    assert isinstance(error, QdrantIndexCollectionMissingError)
    assert error.message == "색인이 없다"
    message = caplog.records[0].getMessage()
    assert "error=QdrantIndexCollectionMissingError" in message
    assert "cause=none" in message


def test_describe_cause_masks_credentials_in_the_message() -> None:
    cause = ConnectionError("cannot reach http://kant:hunter2@qdrant:6333")
    description = describe_cause(cause)
    assert "hunter2" not in description
    assert description.startswith("ConnectionError: ")


def test_describe_cause_cuts_a_long_message() -> None:
    description = describe_cause(RuntimeError("x" * (CAUSE_MESSAGE_LIMIT * 3)))
    assert len(description) == len("RuntimeError: ") + CAUSE_MESSAGE_LIMIT


def test_describe_cause_keeps_a_multiline_message_on_one_line() -> None:
    description = describe_cause(RuntimeError("first line\n  second line\r\nthird"))
    assert description == "RuntimeError: first line second line third"


def test_describe_cause_reports_none_without_a_cause() -> None:
    assert describe_cause(None) == "none"
