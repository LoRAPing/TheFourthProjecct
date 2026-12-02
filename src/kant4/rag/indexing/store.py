from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from kant4.shared_model.errors import InvalidInputError
from kant4.shared_model.types import Chunk, IndexManifest, RetrievedChunk


@runtime_checkable
class IndexStore(Protocol):
    def write_index(
        self,
        index_name: str,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
        manifest: IndexManifest,
    ) -> None: ...

    def search_by_vector(
        self, index_name: str, query_vector: Sequence[float], limit: int
    ) -> list[RetrievedChunk]: ...

    def search_by_keywords(
        self, index_name: str, query_text: str, limit: int
    ) -> list[RetrievedChunk]: ...

    def read_manifest(self, index_name: str) -> IndexManifest | None: ...


def check_manifest_matches_index_name(index_name: str, manifest: IndexManifest) -> None:
    if manifest.index_name != index_name:
        raise InvalidInputError(
            f"매니페스트의 색인 이름이 쓰려는 색인과 다르다: "
            f"{manifest.index_name} != {index_name}"
        )
