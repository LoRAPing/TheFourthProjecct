import uuid

import pytest

from kant4.rag.indexing import QdrantChunkPayloadError, QdrantManifestPayloadError
from kant4.rag.indexing.qdrant_payload import (
    EMPTY_INDEX_VECTOR_SIZE,
    MANIFEST_POINT_ID,
    build_chunk_point,
    build_manifest_collection_name,
    build_manifest_point,
    build_point_id,
    check_index_name,
    find_collection_vector_size,
    read_chunk_from_payload,
    read_manifest_from_payload,
)
from kant4.shared_model.errors import IngestError, InvalidInputError
from kant4.shared_model.types import Chunk
from tests.rag.builders import STORE_CHUNKS, STORE_VECTORS, build_chunk
from tests.shared_model.factories import build_index_manifest

INDEX_NAME = "sample-index"


def test_build_point_id_is_the_uuid5_of_the_chunk_id() -> None:
    assert build_point_id("doc-a#0") == str(uuid.uuid5(uuid.NAMESPACE_URL, "doc-a#0"))


def test_build_point_id_is_stable_and_distinct_per_chunk_id() -> None:
    assert build_point_id("doc-a#0") == build_point_id("doc-a#0")
    assert build_point_id("doc-a#0") != build_point_id("doc-a#1")


def test_build_chunk_point_carries_the_vector_and_the_json_payload() -> None:
    chunk = build_chunk("doc-a#0", "본문", title="제목", pages=(1, 2))
    point = build_chunk_point(chunk, (0.5, 0.25))
    assert point.id == build_point_id("doc-a#0")
    assert point.vector == [0.5, 0.25]
    assert point.payload == chunk.model_dump(mode="json")
    assert Chunk.model_validate(point.payload) == chunk


def test_build_manifest_point_uses_the_fixed_id_and_wraps_the_manifest() -> None:
    manifest = build_index_manifest()
    point = build_manifest_point(manifest)
    assert point.id == MANIFEST_POINT_ID
    assert point.vector == [0.0]
    assert point.payload == {"manifest": manifest.model_dump(mode="json")}


def test_build_manifest_collection_name_appends_the_suffix() -> None:
    assert build_manifest_collection_name(INDEX_NAME) == f"{INDEX_NAME}__manifest"


@pytest.mark.parametrize("index_name", ["default", "findart-v1", "a.b_c", "A1"])
def test_check_index_name_accepts_usable_names(index_name: str) -> None:
    check_index_name(index_name)


@pytest.mark.parametrize(
    "index_name", ["", "-a", ".a", "a/b", "a b", "a?b", "한글", "x__manifest"]
)
def test_check_index_name_rejects_unusable_names(index_name: str) -> None:
    with pytest.raises(InvalidInputError):
        check_index_name(index_name)


def test_find_collection_vector_size_returns_the_common_dimension() -> None:
    assert find_collection_vector_size(STORE_CHUNKS, STORE_VECTORS) == len(
        STORE_VECTORS[0]
    )


def test_find_collection_vector_size_returns_placeholder_size_for_no_chunks() -> None:
    assert find_collection_vector_size([], []) == EMPTY_INDEX_VECTOR_SIZE


def test_find_collection_vector_size_rejects_mismatched_counts() -> None:
    with pytest.raises(IngestError, match="청크 수와 벡터 수"):
        find_collection_vector_size(STORE_CHUNKS, STORE_VECTORS[:1])


def test_find_collection_vector_size_rejects_mixed_dimensions() -> None:
    with pytest.raises(IngestError, match="차원"):
        find_collection_vector_size(STORE_CHUNKS, [[1.0, 0.0], [1.0]])


def test_read_chunk_from_payload_restores_the_chunk() -> None:
    chunk = build_chunk("doc-a#0", "본문", pages=(3,))
    assert read_chunk_from_payload(chunk.model_dump(mode="json"), INDEX_NAME) == chunk


@pytest.mark.parametrize("payload", [None, {}, {"chunk_id": "doc-a#0"}])
def test_read_chunk_from_payload_raises_named_error_for_unreadable_payload(
    payload: dict[str, object] | None,
) -> None:
    with pytest.raises(QdrantChunkPayloadError) as raised:
        read_chunk_from_payload(payload, INDEX_NAME)
    assert raised.value.__cause__ is not None


def test_read_manifest_from_payload_restores_the_manifest() -> None:
    manifest = build_index_manifest()
    payload = build_manifest_point(manifest).payload
    assert read_manifest_from_payload(payload, INDEX_NAME) == manifest


@pytest.mark.parametrize("payload", [None, {}, {"manifest": {"index_name": "x"}}])
def test_read_manifest_from_payload_raises_named_error_for_unreadable_payload(
    payload: dict[str, object] | None,
) -> None:
    with pytest.raises(QdrantManifestPayloadError) as raised:
        read_manifest_from_payload(payload, INDEX_NAME)
    assert raised.value.__cause__ is not None
