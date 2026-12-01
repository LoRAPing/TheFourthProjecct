from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from kant4.shared_model.types import Chunk, IndexManifest, RetrievedChunk


@runtime_checkable
class IndexStore(Protocol):
    def write_chunks(
        self,
        index_name: str,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
    ) -> None: ...

    def search_by_vector(
        self, index_name: str, query_vector: Sequence[float], limit: int
    ) -> list[RetrievedChunk]: ...

    def search_by_keywords(
        self, index_name: str, query_text: str, limit: int
    ) -> list[RetrievedChunk]: ...

    def read_manifest(self, index_name: str) -> IndexManifest | None: ...

    def write_manifest(self, manifest: IndexManifest) -> None: ...
