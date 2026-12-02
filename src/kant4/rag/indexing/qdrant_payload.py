import re
import uuid
from collections.abc import Mapping, Sequence

from qdrant_client.models import PointStruct

from kant4.rag.indexing.errors import (
    QdrantChunkPayloadError,
    QdrantManifestPayloadError,
    wrap_qdrant_errors,
)
from kant4.rag.indexing.json_store import INDEX_NAME_PATTERN
from kant4.shared_model.errors import IngestError, InvalidInputError
from kant4.shared_model.types import Chunk, IndexManifest

MANIFEST_COLLECTION_SUFFIX = "__manifest"
BUILD_COLLECTION_INFIX = "__build_"
BUILD_ID_LENGTH = 12
BUILD_SUFFIX_PATTERN = re.compile(
    rf"{BUILD_COLLECTION_INFIX}[0-9a-f]{{{BUILD_ID_LENGTH}}}"
)
ENDS_WITH_BUILD_SUFFIX = re.compile(rf"{BUILD_SUFFIX_PATTERN.pattern}$")
MANIFEST_POINT_ID = 1
MANIFEST_PAYLOAD_KEY = "manifest"
MANIFEST_VECTOR_SIZE = 1
EMPTY_INDEX_VECTOR_SIZE = 1
UPSERT_BATCH_SIZE = 256

READ_CHUNK_PAYLOAD_ACTION = "read_qdrant_chunk_payload"
READ_MANIFEST_PAYLOAD_ACTION = "read_qdrant_manifest_payload"

QdrantPayload = Mapping[str, object]


def check_index_name(index_name: str) -> None:
    if not INDEX_NAME_PATTERN.fullmatch(index_name):
        raise InvalidInputError(
            "색인 이름은 영문자·숫자로 시작하고 영문자·숫자·점·밑줄·하이픈만 쓴다"
        )
    if ENDS_WITH_BUILD_SUFFIX.search(index_name):
        raise InvalidInputError(
            f"색인 이름은 {BUILD_COLLECTION_INFIX}와 영소문자·숫자 "
            f"{BUILD_ID_LENGTH}자로 끝날 수 없다: {index_name}"
        )
    if index_name.endswith(MANIFEST_COLLECTION_SUFFIX):
        raise InvalidInputError(
            f"색인 이름은 {MANIFEST_COLLECTION_SUFFIX} 로 끝날 수 없다: {index_name}"
        )


def build_build_collection_name(index_name: str) -> str:
    return f"{index_name}{BUILD_COLLECTION_INFIX}{uuid.uuid4().hex[:BUILD_ID_LENGTH]}"


def is_build_collection_of(index_name: str, collection_name: str) -> bool:
    if not collection_name.startswith(index_name):
        return False
    suffix = collection_name[len(index_name) :]
    return BUILD_SUFFIX_PATTERN.fullmatch(suffix) is not None


def build_manifest_collection_name(index_name: str) -> str:
    return f"{index_name}{MANIFEST_COLLECTION_SUFFIX}"


def build_point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def build_chunk_point(chunk: Chunk, vector: Sequence[float]) -> PointStruct:
    return PointStruct(
        id=build_point_id(chunk.chunk_id),
        vector=list(vector),
        payload=chunk.model_dump(mode="json"),
    )


def build_manifest_point(manifest: IndexManifest) -> PointStruct:
    return PointStruct(
        id=MANIFEST_POINT_ID,
        vector=[0.0] * MANIFEST_VECTOR_SIZE,
        payload={MANIFEST_PAYLOAD_KEY: manifest.model_dump(mode="json")},
    )


def find_collection_vector_size(
    chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]
) -> int:
    if len(chunks) != len(vectors):
        raise IngestError(
            f"청크 수와 벡터 수가 다르다 ({len(chunks)} != {len(vectors)})"
        )
    dimensions = {len(vector) for vector in vectors}
    if len(dimensions) > 1:
        raise IngestError("벡터 차원이 서로 다르다")
    return dimensions.pop() if dimensions else EMPTY_INDEX_VECTOR_SIZE


def read_chunk_from_payload(payload: QdrantPayload | None, index_name: str) -> Chunk:
    with wrap_qdrant_errors(
        QdrantChunkPayloadError, READ_CHUNK_PAYLOAD_ACTION, index_name
    ):
        chunk = Chunk.model_validate(payload)
    return chunk


def read_manifest_from_payload(
    payload: QdrantPayload | None, index_name: str
) -> IndexManifest:
    with wrap_qdrant_errors(
        QdrantManifestPayloadError, READ_MANIFEST_PAYLOAD_ACTION, index_name
    ):
        if payload is None:
            raise ValueError("manifest 점에 payload 가 없다")
        manifest = IndexManifest.model_validate(payload[MANIFEST_PAYLOAD_KEY])
    return manifest
