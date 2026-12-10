from collections.abc import Sequence
from dataclasses import dataclass

from kant4.rag.indexing.contents import IndexContents
from kant4.rag.indexing.store import check_manifest_matches_index_name
from kant4.shared_model.errors import IndexNotReadyError
from kant4.shared_model.types import Chunk, IndexManifest, RetrievedChunk


@dataclass(frozen=True)
class MemoryIndexRecord:
    contents: IndexContents
    manifest: IndexManifest


class InMemoryIndexStore:
    def __init__(self) -> None:
        self._records_by_name: dict[str, MemoryIndexRecord] = {}

    def write_index(
        self,
        index_name: str,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
        manifest: IndexManifest,
    ) -> None:
        check_manifest_matches_index_name(index_name, manifest)
        record = MemoryIndexRecord(IndexContents(chunks, vectors), manifest)
        self._records_by_name[index_name] = record

    def search_by_vector(
        self, index_name: str, query_vector: Sequence[float], limit: int
    ) -> list[RetrievedChunk]:
        return self._find_contents(index_name).rank_by_vector(query_vector, limit)

    def search_by_keywords(
        self, index_name: str, query_text: str, limit: int
    ) -> list[RetrievedChunk]:
        return self._find_contents(index_name).rank_by_keywords(query_text, limit)

    def read_manifest(self, index_name: str) -> IndexManifest | None:
        record = self._records_by_name.get(index_name)
        return None if record is None else record.manifest

    def _find_contents(self, index_name: str) -> IndexContents:
        record = self._records_by_name.get(index_name)
        if record is None:
            raise IndexNotReadyError(f"색인이 없다: {index_name}")
        return record.contents
