from collections.abc import Sequence

from kant4.rag.indexing.contents import IndexContents
from kant4.shared_model.errors import IndexNotReadyError, IngestError
from kant4.shared_model.types import Chunk, IndexManifest, RetrievedChunk


class InMemoryIndexStore:
    def __init__(self) -> None:
        self._contents_by_name: dict[str, IndexContents] = {}
        self._manifests_by_name: dict[str, IndexManifest] = {}

    def write_chunks(
        self,
        index_name: str,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
    ) -> None:
        self._contents_by_name[index_name] = IndexContents(chunks, vectors)
        self._manifests_by_name.pop(index_name, None)

    def search_by_vector(
        self, index_name: str, query_vector: Sequence[float], limit: int
    ) -> list[RetrievedChunk]:
        return self._find_contents(index_name).rank_by_vector(query_vector, limit)

    def search_by_keywords(
        self, index_name: str, query_text: str, limit: int
    ) -> list[RetrievedChunk]:
        return self._find_contents(index_name).rank_by_keywords(query_text, limit)

    def read_manifest(self, index_name: str) -> IndexManifest | None:
        return self._manifests_by_name.get(index_name)

    def write_manifest(self, manifest: IndexManifest) -> None:
        if manifest.index_name not in self._contents_by_name:
            raise IngestError(
                f"청크를 쓰기 전에는 매니페스트를 쓸 수 없다: {manifest.index_name}"
            )
        self._manifests_by_name[manifest.index_name] = manifest

    def _find_contents(self, index_name: str) -> IndexContents:
        contents = self._contents_by_name.get(index_name)
        if contents is None:
            raise IndexNotReadyError(f"색인이 없다: {index_name}")
        return contents
