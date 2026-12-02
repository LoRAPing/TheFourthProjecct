import threading
from collections.abc import Sequence

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import Distance, ScoredPoint, VectorParams

from kant4.rag.indexing.contents import ChunkKeywordRanker, rank_scored_chunks
from kant4.rag.indexing.errors import (
    QdrantChunkWriteError,
    QdrantClientCloseError,
    QdrantIndexCollectionMissingError,
    QdrantKeywordIndexLoadError,
    QdrantManifestReadError,
    QdrantManifestWriteError,
    QdrantVectorSearchError,
    build_logged_error,
    wrap_qdrant_errors,
)
from kant4.rag.indexing.qdrant_collections import QdrantCollectionCatalog
from kant4.rag.indexing.qdrant_payload import (
    MANIFEST_POINT_ID,
    MANIFEST_VECTOR_SIZE,
    UPSERT_BATCH_SIZE,
    build_build_collection_name,
    build_chunk_point,
    build_manifest_collection_name,
    build_manifest_point,
    check_index_name,
    find_collection_vector_size,
    read_chunk_from_payload,
    read_manifest_from_payload,
)
from kant4.rag.indexing.store import check_manifest_matches_index_name
from kant4.shared_model.types import Chunk, IndexManifest, RetrievedChunk

SCROLL_PAGE_SIZE = 512
REJECTED_QUERY_ERRORS = (UnexpectedResponse, ValueError)

CLOSE_CLIENT_ACTION = "close_qdrant_client"
WRITE_CHUNKS_ACTION = "write_qdrant_chunks"
WRITE_MANIFEST_ACTION = "write_qdrant_manifest"
READ_MANIFEST_ACTION = "read_qdrant_manifest"
SEARCH_BY_VECTOR_ACTION = "search_qdrant_by_vector"
LOAD_KEYWORD_INDEX_ACTION = "load_qdrant_keyword_index"


class QdrantIndexStore:
    def __init__(self, client: QdrantClient, request_timeout_seconds: int) -> None:
        self._client = client
        self._request_timeout_seconds = request_timeout_seconds
        self._catalog = QdrantCollectionCatalog(client, request_timeout_seconds)
        self._keyword_rankers_by_name: dict[str, ChunkKeywordRanker] = {}
        self._keyword_rankers_lock = threading.Lock()

    def write_index(
        self,
        index_name: str,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
        manifest: IndexManifest,
    ) -> None:
        check_index_name(index_name)
        check_manifest_matches_index_name(index_name, manifest)
        vector_size = find_collection_vector_size(chunks, vectors)
        build_collection_name = build_build_collection_name(index_name)
        try:
            self._write_build_collection(
                index_name, build_collection_name, vector_size, (chunks, vectors)
            )
            self._write_build_manifest(index_name, build_collection_name, manifest)
        except BaseException:
            self._catalog.discard_unpublished_collection(
                index_name, build_collection_name
            )
            raise
        self._catalog.publish_collection(index_name, build_collection_name)
        self._discard_keyword_ranker(index_name)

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

    def close(self) -> None:
        with wrap_qdrant_errors(QdrantClientCloseError, CLOSE_CLIENT_ACTION, None):
            self._client.close()

    def _write_build_collection(
        self,
        index_name: str,
        build_collection_name: str,
        vector_size: int,
        chunks_with_vectors: tuple[Sequence[Chunk], Sequence[Sequence[float]]],
    ) -> None:
        chunks, vectors = chunks_with_vectors
        with wrap_qdrant_errors(QdrantChunkWriteError, WRITE_CHUNKS_ACTION, index_name):
            self._catalog.create_cosine_collection(build_collection_name, vector_size)
            self._upsert_chunk_batches(build_collection_name, chunks, vectors)

    def _write_build_manifest(
        self, index_name: str, build_collection_name: str, manifest: IndexManifest
    ) -> None:
        with wrap_qdrant_errors(
            QdrantManifestWriteError, WRITE_MANIFEST_ACTION, index_name
        ):
            self._upsert_manifest_point(build_collection_name, manifest)

    def _discard_keyword_ranker(self, index_name: str) -> None:
        with self._keyword_rankers_lock:
            self._keyword_rankers_by_name.pop(index_name, None)

    def _upsert_chunk_batches(
        self,
        collection_name: str,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
    ) -> None:
        for start in range(0, len(chunks), UPSERT_BATCH_SIZE):
            stop = start + UPSERT_BATCH_SIZE
            self._client.upsert(
                collection_name,
                points=[
                    build_chunk_point(chunk, vector)
                    for chunk, vector in zip(
                        chunks[start:stop], vectors[start:stop], strict=True
                    )
                ],
                timeout=self._request_timeout_seconds,
            )

    def _require_chunk_collection(self, index_name: str, action: str) -> None:
        if self._catalog.resolve_physical_name(index_name) is None:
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
        physical_name = self._catalog.resolve_physical_name(index_name)
        if physical_name is None:
            return None
        manifest_collection_name = build_manifest_collection_name(physical_name)
        if not self._client.collection_exists(manifest_collection_name):
            return None
        records = self._client.retrieve(
            manifest_collection_name,
            ids=[MANIFEST_POINT_ID],
            with_payload=True,
            with_vectors=False,
            timeout=self._request_timeout_seconds,
        )
        return records[0].payload if records else None

    def _upsert_manifest_point(
        self, build_collection_name: str, manifest: IndexManifest
    ) -> None:
        manifest_collection_name = build_manifest_collection_name(build_collection_name)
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
