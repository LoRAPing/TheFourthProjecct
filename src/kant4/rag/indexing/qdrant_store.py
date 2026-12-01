import threading
from collections.abc import Sequence

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import Distance, ScoredPoint, VectorParams

from kant4.rag.indexing.contents import ChunkKeywordRanker, rank_scored_chunks
from kant4.rag.indexing.errors import (
    QdrantChunksNotWrittenError,
    QdrantChunkWriteError,
    QdrantIndexCollectionMissingError,
    QdrantIndexDeleteError,
    QdrantKeywordIndexLoadError,
    QdrantManifestReadError,
    QdrantManifestWriteError,
    QdrantVectorSearchError,
    build_logged_error,
    wrap_qdrant_errors,
)
from kant4.rag.indexing.qdrant_payload import (
    MANIFEST_POINT_ID,
    MANIFEST_VECTOR_SIZE,
    UPSERT_BATCH_SIZE,
    build_chunk_point,
    build_manifest_collection_name,
    build_manifest_point,
    check_index_name,
    find_collection_vector_size,
    read_chunk_from_payload,
    read_manifest_from_payload,
)
from kant4.shared_model.types import Chunk, IndexManifest, RetrievedChunk

SCROLL_PAGE_SIZE = 512
REJECTED_QUERY_ERRORS = (UnexpectedResponse, ValueError)

DELETE_INDEX_ACTION = "delete_qdrant_index"
WRITE_CHUNKS_ACTION = "write_qdrant_chunks"
WRITE_MANIFEST_ACTION = "write_qdrant_manifest"
READ_MANIFEST_ACTION = "read_qdrant_manifest"
SEARCH_BY_VECTOR_ACTION = "search_qdrant_by_vector"
LOAD_KEYWORD_INDEX_ACTION = "load_qdrant_keyword_index"
CHECK_CHUNKS_WRITTEN_ACTION = "check_qdrant_chunks_written"


class QdrantIndexStore:
    def __init__(self, client: QdrantClient, request_timeout_seconds: int) -> None:
        self._client = client
        self._request_timeout_seconds = request_timeout_seconds
        self._keyword_rankers_by_name: dict[str, ChunkKeywordRanker] = {}
        self._keyword_rankers_lock = threading.Lock()

    def write_chunks(
        self,
        index_name: str,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
    ) -> None:
        check_index_name(index_name)
        vector_size = find_collection_vector_size(chunks, vectors)
        self._discard_keyword_ranker(index_name)
        self._delete_index_collections(index_name)
        with wrap_qdrant_errors(QdrantChunkWriteError, WRITE_CHUNKS_ACTION, index_name):
            self._create_cosine_collection(index_name, vector_size)
            self._upsert_chunk_batches(index_name, chunks, vectors)

    def search_by_vector(
        self, index_name: str, query_vector: Sequence[float], limit: int
    ) -> list[RetrievedChunk]:
        check_index_name(index_name)
        scored_points = self._query_scored_points(index_name, query_vector, limit)
        scored_chunks = [
            (read_chunk_from_payload(point.payload, index_name), point.score)
            for point in scored_points
        ]
        return rank_scored_chunks(scored_chunks, limit)

    def search_by_keywords(
        self, index_name: str, query_text: str, limit: int
    ) -> list[RetrievedChunk]:
        check_index_name(index_name)
        return self._find_keyword_ranker(index_name).rank_chunks(query_text, limit)

    def read_manifest(self, index_name: str) -> IndexManifest | None:
        check_index_name(index_name)
        with wrap_qdrant_errors(
            QdrantManifestReadError, READ_MANIFEST_ACTION, index_name
        ):
            manifest_payload = self._retrieve_manifest_payload(index_name)
        if manifest_payload is None:
            return None
        return read_manifest_from_payload(manifest_payload, index_name)

    def write_manifest(self, manifest: IndexManifest) -> None:
        index_name = manifest.index_name
        check_index_name(index_name)
        with wrap_qdrant_errors(
            QdrantManifestWriteError, WRITE_MANIFEST_ACTION, index_name
        ):
            self._require_chunks_written(index_name)
            self._upsert_manifest_point(manifest)

    def _discard_keyword_ranker(self, index_name: str) -> None:
        with self._keyword_rankers_lock:
            self._keyword_rankers_by_name.pop(index_name, None)

    def _delete_index_collections(self, index_name: str) -> None:
        collection_names = (build_manifest_collection_name(index_name), index_name)
        with wrap_qdrant_errors(
            QdrantIndexDeleteError, DELETE_INDEX_ACTION, index_name
        ):
            for collection_name in collection_names:
                if self._client.collection_exists(collection_name):
                    self._client.delete_collection(
                        collection_name, timeout=self._request_timeout_seconds
                    )

    def _create_cosine_collection(self, collection_name: str, vector_size: int) -> None:
        self._client.create_collection(
            collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            timeout=self._request_timeout_seconds,
        )

    def _upsert_chunk_batches(
        self,
        index_name: str,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
    ) -> None:
        for start in range(0, len(chunks), UPSERT_BATCH_SIZE):
            stop = start + UPSERT_BATCH_SIZE
            self._client.upsert(
                index_name,
                points=[
                    build_chunk_point(chunk, vector)
                    for chunk, vector in zip(
                        chunks[start:stop], vectors[start:stop], strict=True
                    )
                ],
                timeout=self._request_timeout_seconds,
            )

    def _require_chunk_collection(self, index_name: str, action: str) -> None:
        if not self._client.collection_exists(index_name):
            raise build_logged_error(
                QdrantIndexCollectionMissingError,
                action,
                index_name,
                f"색인이 없다: {index_name}. 색인을 만든 뒤 서버를 다시 시작한다",
            )

    def _query_scored_points(
        self, index_name: str, query_vector: Sequence[float], limit: int
    ) -> list[ScoredPoint]:
        with wrap_qdrant_errors(
            QdrantVectorSearchError, SEARCH_BY_VECTOR_ACTION, index_name
        ):
            try:
                scored_points = self._query_points(index_name, query_vector, limit)
            except REJECTED_QUERY_ERRORS as rejection:
                scored_points = self._resolve_rejected_query(index_name, rejection)
        return scored_points

    def _query_points(
        self, index_name: str, query_vector: Sequence[float], limit: int
    ) -> list[ScoredPoint]:
        response = self._client.query_points(
            index_name,
            query=list(query_vector),
            limit=limit,
            with_payload=True,
            with_vectors=False,
            timeout=self._request_timeout_seconds,
        )
        return list(response.points)

    def _resolve_rejected_query(
        self, index_name: str, rejection: Exception
    ) -> list[ScoredPoint]:
        self._require_chunk_collection(index_name, SEARCH_BY_VECTOR_ACTION)
        if self._count_points(index_name) == 0:
            return []
        raise rejection

    def _count_points(self, collection_name: str) -> int:
        return self._client.count(
            collection_name, exact=True, timeout=self._request_timeout_seconds
        ).count

    def _find_keyword_ranker(self, index_name: str) -> ChunkKeywordRanker:
        with self._keyword_rankers_lock:
            keyword_ranker = self._keyword_rankers_by_name.get(index_name)
            if keyword_ranker is None:
                keyword_ranker = ChunkKeywordRanker(self._scroll_all_chunks(index_name))
                self._keyword_rankers_by_name[index_name] = keyword_ranker
            return keyword_ranker

    def _scroll_all_chunks(self, index_name: str) -> list[Chunk]:
        with wrap_qdrant_errors(
            QdrantKeywordIndexLoadError, LOAD_KEYWORD_INDEX_ACTION, index_name
        ):
            self._require_chunk_collection(index_name, LOAD_KEYWORD_INDEX_ACTION)
            chunk_payloads = self._scroll_all_payloads(index_name)
        return [
            read_chunk_from_payload(payload, index_name) for payload in chunk_payloads
        ]

    def _scroll_all_payloads(self, index_name: str) -> list[dict[str, object] | None]:
        payloads: list[dict[str, object] | None] = []
        next_offset = None
        while True:
            records, next_offset = self._client.scroll(
                index_name,
                limit=SCROLL_PAGE_SIZE,
                offset=next_offset,
                with_payload=True,
                with_vectors=False,
                timeout=self._request_timeout_seconds,
            )
            payloads.extend(record.payload for record in records)
            if next_offset is None:
                return payloads

    def _retrieve_manifest_payload(self, index_name: str) -> dict[str, object] | None:
        manifest_collection_name = build_manifest_collection_name(index_name)
        if not self._client.collection_exists(manifest_collection_name):
            return None
        if not self._client.collection_exists(index_name):
            return None
        records = self._client.retrieve(
            manifest_collection_name,
            ids=[MANIFEST_POINT_ID],
            with_payload=True,
            with_vectors=False,
            timeout=self._request_timeout_seconds,
        )
        return records[0].payload if records else None

    def _require_chunks_written(self, index_name: str) -> None:
        if not self._client.collection_exists(index_name):
            raise build_logged_error(
                QdrantChunksNotWrittenError,
                CHECK_CHUNKS_WRITTEN_ACTION,
                index_name,
                f"청크를 쓰기 전에는 매니페스트를 쓸 수 없다: {index_name}",
            )

    def _upsert_manifest_point(self, manifest: IndexManifest) -> None:
        manifest_collection_name = build_manifest_collection_name(manifest.index_name)
        if not self._client.collection_exists(manifest_collection_name):
            self._client.create_collection(
                manifest_collection_name,
                vectors_config=VectorParams(
                    size=MANIFEST_VECTOR_SIZE, distance=Distance.EUCLID
                ),
                timeout=self._request_timeout_seconds,
            )
        self._client.upsert(
            manifest_collection_name,
            points=[build_manifest_point(manifest)],
            timeout=self._request_timeout_seconds,
        )
