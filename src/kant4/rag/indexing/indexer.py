import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from pydantic import JsonValue

from kant4.rag.indexing.chunker import DocumentChunker
from kant4.rag.indexing.reader import DocumentFileReader
from kant4.rag.indexing.store import IndexStore
from kant4.shared_model.errors import IngestError
from kant4.shared_model.interfaces import Embedder, ProgressCallback
from kant4.shared_model.types import (
    Chunk,
    IndexBuildRequest,
    IndexManifest,
    IndexProgress,
    IngestFailure,
    SourceDocument,
)

PARSE_STAGE = "parse"
CHUNK_STAGE = "chunk"
EMBED_STAGE = "embed"
UPSERT_STAGE = "upsert"
EMBED_BATCH_SIZE = 64
MERGED_CHUNK_COUNT_PARAM = "merged_duplicate_chunk_count"
FAILURE_SUMMARY_LIMIT = 5


@dataclass(frozen=True)
class DeduplicationResult:
    chunks: list[Chunk]
    merged_count: int
    failures: list[IngestFailure]


def calculate_chunk_fingerprint(chunks: Sequence[Chunk]) -> str:
    payload = json.dumps(
        [[chunk.chunk_id, chunk.text] for chunk in chunks], ensure_ascii=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def remove_duplicate_chunks(chunks: Sequence[Chunk]) -> DeduplicationResult:
    seen_chunk_ids: set[str] = set()
    seen_texts: set[str] = set()
    kept_chunks: list[Chunk] = []
    failures: list[IngestFailure] = []
    merged_count = 0
    for chunk in chunks:
        if chunk.chunk_id in seen_chunk_ids:
            failures.append(
                IngestFailure(
                    doc_id=chunk.doc_id,
                    stage=CHUNK_STAGE,
                    reason=f"중복 chunk_id: {chunk.chunk_id}",
                )
            )
            continue
        seen_chunk_ids.add(chunk.chunk_id)
        if chunk.text in seen_texts:
            merged_count += 1
            continue
        seen_texts.add(chunk.text)
        kept_chunks.append(chunk)
    return DeduplicationResult(
        chunks=kept_chunks, merged_count=merged_count, failures=failures
    )


def summarize_failures(failures: Sequence[IngestFailure]) -> str:
    summary = "; ".join(
        f"{failure.doc_id}: {failure.reason}"
        for failure in failures[:FAILURE_SUMMARY_LIMIT]
    )
    return summary or "원인 미상"


class ProgressReporter:
    def __init__(self, callback: ProgressCallback | None) -> None:
        self._callback = callback

    def report_stage(self, stage: str, done: int, total: int) -> None:
        if self._callback is not None:
            self._callback(IndexProgress(stage=stage, done=done, total=total))


class RagIndexer:
    def __init__(
        self,
        embedder: Embedder,
        store: IndexStore,
        reader: DocumentFileReader | None = None,
        chunker: DocumentChunker | None = None,
        index_params: Mapping[str, JsonValue] | None = None,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._reader = DocumentFileReader() if reader is None else reader
        self._chunker = (
            DocumentChunker(embedder.count_tokens, embedder.max_input_tokens)
            if chunker is None
            else chunker
        )
        self._index_params = {} if index_params is None else dict(index_params)

    def build_index(
        self,
        request: IndexBuildRequest,
        report_progress: ProgressCallback | None = None,
    ) -> IndexManifest:
        self._check_index_can_be_written(request)
        reporter = ProgressReporter(report_progress)
        read_result = self._reader.read_documents(request.documents_dir)
        failures = list(read_result.failures)
        reporter.report_stage(
            PARSE_STAGE,
            len(read_result.documents),
            len(read_result.documents) + len(read_result.failures),
        )
        chunks = self._split_documents(read_result.documents, failures, reporter)
        deduplicated = remove_duplicate_chunks(chunks)
        failures.extend(deduplicated.failures)
        if not deduplicated.chunks:
            raise IngestError(
                "색인할 청크가 없다 (기존 색인은 그대로 둔다): "
                f"{summarize_failures(failures)}"
            )
        vectors = self._embed_chunks(deduplicated.chunks, reporter)
        manifest = self._build_manifest(request, deduplicated, failures)
        self._store.write_index(
            request.index_name, deduplicated.chunks, vectors, manifest
        )
        reporter.report_stage(
            UPSERT_STAGE, len(deduplicated.chunks), len(deduplicated.chunks)
        )
        return manifest

    def get_manifest(self, index_name: str) -> IndexManifest | None:
        return self._store.read_manifest(index_name)

    def _check_index_can_be_written(self, request: IndexBuildRequest) -> None:
        if request.rebuild:
            return
        if self._store.read_manifest(request.index_name) is not None:
            raise IngestError(
                f"이미 있는 색인이다: {request.index_name}. "
                "덮어쓰려면 rebuild 옵션을 켜고 다시 요청한다"
            )

    def _split_documents(
        self,
        documents: Sequence[SourceDocument],
        failures: list[IngestFailure],
        reporter: ProgressReporter,
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        for position, document in enumerate(documents, start=1):
            try:
                document_chunks = self._chunker.split_document(document)
            except IngestError as error:
                failures.append(
                    IngestFailure(
                        doc_id=document.doc_id, stage=CHUNK_STAGE, reason=error.message
                    )
                )
            else:
                if not document_chunks:
                    failures.append(
                        IngestFailure(
                            doc_id=document.doc_id,
                            stage=CHUNK_STAGE,
                            reason="본문이 비어 있다 (색인에서 뺀다)",
                        )
                    )
                chunks.extend(document_chunks)
            reporter.report_stage(CHUNK_STAGE, position, len(documents))
        return chunks

    def _embed_chunks(
        self, chunks: Sequence[Chunk], reporter: ProgressReporter
    ) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(chunks), EMBED_BATCH_SIZE):
            batch_texts = [
                chunk.text for chunk in chunks[start : start + EMBED_BATCH_SIZE]
            ]
            vectors.extend(self._embedder.embed_chunks(batch_texts))
            reporter.report_stage(EMBED_STAGE, len(vectors), len(chunks))
        return vectors

    def _build_manifest(
        self,
        request: IndexBuildRequest,
        deduplicated: DeduplicationResult,
        failures: list[IngestFailure],
    ) -> IndexManifest:
        params: dict[str, JsonValue] = {
            **self._index_params,
            **request.params,
            MERGED_CHUNK_COUNT_PARAM: deduplicated.merged_count,
        }
        return IndexManifest(
            index_name=request.index_name,
            embedder_id=self._embedder.embedder_id,
            embedding_dim=self._embedder.dimension,
            document_count=len({chunk.doc_id for chunk in deduplicated.chunks}),
            chunk_count=len(deduplicated.chunks),
            fingerprint=calculate_chunk_fingerprint(deduplicated.chunks),
            max_chunk_tokens=self._chunker.max_chunk_tokens,
            created_at=datetime.now(UTC),
            params=params,
            failures=failures,
        )
