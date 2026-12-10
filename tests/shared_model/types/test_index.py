from pathlib import Path

import pytest
from pydantic import ValidationError

from kant4.shared_model.types import (
    Chunk,
    IndexBuildRequest,
    IndexManifest,
    IndexProgress,
    IngestFailure,
    SourceDocument,
)
from tests.shared_model.factories import build_index_manifest

NEGATIVE_COUNT = -1


def build_chunk_payload() -> dict[str, object]:
    return {
        "chunk_id": "doc-1#0",
        "doc_id": "doc-1",
        "source": "doc-1.md",
        "text": "본문",
    }


def test_source_document_keeps_fields() -> None:
    document = SourceDocument(doc_id="doc-1", source="doc-1.md", text="본문")
    assert (document.doc_id, document.source, document.text) == (
        "doc-1",
        "doc-1.md",
        "본문",
    )


def test_chunk_defaults_optional_fields() -> None:
    chunk = Chunk.model_validate(build_chunk_payload())
    assert chunk.title is None
    assert chunk.pages is None
    assert chunk.metadata == {}


def test_chunk_does_not_share_default_metadata() -> None:
    first_chunk = Chunk.model_validate(build_chunk_payload())
    second_chunk = Chunk.model_validate(build_chunk_payload())
    assert first_chunk.metadata is not second_chunk.metadata


def test_chunk_accepts_pages_starting_from_one() -> None:
    chunk = Chunk.model_validate({**build_chunk_payload(), "pages": (1, 2, 5)})
    assert chunk.pages == (1, 2, 5)


@pytest.mark.parametrize("pages", [(0,), (1, 0), (NEGATIVE_COUNT,)])
def test_chunk_rejects_page_below_one(pages: tuple[int, ...]) -> None:
    with pytest.raises(ValidationError):
        Chunk.model_validate({**build_chunk_payload(), "pages": pages})


@pytest.mark.parametrize("field_name", ["chunk_id", "doc_id"])
def test_chunk_rejects_empty_identifier(field_name: str) -> None:
    with pytest.raises(ValidationError):
        Chunk.model_validate({**build_chunk_payload(), field_name: ""})


def test_chunk_accepts_json_metadata() -> None:
    metadata = {"section": "intro", "scores": [1, 2.5, None], "nested": {"ok": True}}
    chunk = Chunk.model_validate({**build_chunk_payload(), "metadata": metadata})
    assert chunk.metadata == metadata


def test_chunk_rejects_non_json_metadata() -> None:
    with pytest.raises(ValidationError):
        Chunk.model_validate({**build_chunk_payload(), "metadata": {"key": object()}})


def test_ingest_failure_keeps_fields() -> None:
    failure = IngestFailure(doc_id="doc-1", stage="parse", reason="빈 본문")
    assert (failure.doc_id, failure.stage, failure.reason) == (
        "doc-1",
        "parse",
        "빈 본문",
    )


def test_index_progress_accepts_zero() -> None:
    progress = IndexProgress(stage="embed", done=0, total=0)
    assert (progress.done, progress.total) == (0, 0)


@pytest.mark.parametrize("field_name", ["done", "total"])
def test_index_progress_rejects_negative_count(field_name: str) -> None:
    payload: dict[str, object] = {"stage": "embed", "done": 0, "total": 0}
    with pytest.raises(ValidationError):
        IndexProgress.model_validate({**payload, field_name: NEGATIVE_COUNT})


def test_index_build_request_defaults_optional_fields() -> None:
    request = IndexBuildRequest(documents_dir=Path("documents"), index_name="index-1")
    assert request.rebuild is False
    assert request.params == {}


def test_index_build_request_rejects_empty_index_name() -> None:
    with pytest.raises(ValidationError):
        IndexBuildRequest(documents_dir=Path("documents"), index_name="")


def test_index_build_request_converts_text_to_path() -> None:
    request = IndexBuildRequest.model_validate(
        {"documents_dir": "documents", "index_name": "index-1"}
    )
    assert request.documents_dir == Path("documents")


def test_index_manifest_defaults_failures_to_empty() -> None:
    assert build_index_manifest().failures == []


def test_index_manifest_keeps_failures() -> None:
    failure = IngestFailure(doc_id="doc-1", stage="parse", reason="빈 본문")
    payload = {**build_index_manifest().model_dump(), "failures": [failure]}
    assert IndexManifest.model_validate(payload).failures == [failure]


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        ("embedding_dim", 0),
        ("document_count", NEGATIVE_COUNT),
        ("chunk_count", NEGATIVE_COUNT),
        ("fingerprint", ""),
        ("max_chunk_tokens", 0),
    ],
)
def test_index_manifest_rejects_out_of_range_value(
    field_name: str, invalid_value: object
) -> None:
    payload = {**build_index_manifest().model_dump(), field_name: invalid_value}
    with pytest.raises(ValidationError):
        IndexManifest.model_validate(payload)
