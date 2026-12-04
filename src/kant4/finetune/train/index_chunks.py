import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from kant4.rag.indexing.json_store import StoredIndex
from kant4.shared_model.types import Chunk

from .settings import SftRunSettings

INDEX_CHUNKS_FILE_GUIDANCE = (
    "settings.index_chunks_path 가 JsonFileIndexStore 가 쓴 색인 JSON 파일"
    "(<index_name>.json, manifest·chunks·vectors)을 가리키는지 확인한다."
)


class IndexChunksReadError(Exception):
    pass


@dataclass(frozen=True)
class IndexChunksFile:
    path: str
    file_name: str
    file_sha256: str
    chunk_count: int


@dataclass(frozen=True)
class IndexChunkCatalog:
    source_file: IndexChunksFile
    chunks_by_id: Mapping[str, Chunk]
    chunks_by_source: Mapping[str, tuple[Chunk, ...]]


def read_index_file_bytes(index_path: Path) -> bytes:
    try:
        return index_path.read_bytes()
    except OSError as error:
        raise IndexChunksReadError(
            f"색인 JSON 파일을 열지 못했다: {index_path} ({type(error).__name__}). "
            f"{INDEX_CHUNKS_FILE_GUIDANCE}"
        ) from error


def read_index_file_sha256(path: str | Path) -> str:
    return hashlib.sha256(read_index_file_bytes(Path(path))).hexdigest()


def parse_stored_index_chunks(index_bytes: bytes, index_path: Path) -> list[Chunk]:
    try:
        stored_index = StoredIndex.model_validate_json(index_bytes)
    except ValidationError as error:
        raise IndexChunksReadError(
            f"색인 JSON 파일 형식이 StoredIndex 와 다르다: {index_path} "
            f"({error.error_count()}개 오류). {INDEX_CHUNKS_FILE_GUIDANCE}"
        ) from error
    return stored_index.chunks


def group_chunks_by_source(chunks: Sequence[Chunk]) -> dict[str, tuple[Chunk, ...]]:
    chunks_by_source: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        chunks_by_source.setdefault(chunk.source, []).append(chunk)
    return {
        source: tuple(source_chunks)
        for source, source_chunks in chunks_by_source.items()
    }


def read_index_chunk_catalog(path: str | Path) -> IndexChunkCatalog:
    index_path = Path(path)
    index_bytes = read_index_file_bytes(index_path)
    chunks = parse_stored_index_chunks(index_bytes, index_path)
    return IndexChunkCatalog(
        source_file=IndexChunksFile(
            path=str(path),
            file_name=index_path.name,
            file_sha256=hashlib.sha256(index_bytes).hexdigest(),
            chunk_count=len(chunks),
        ),
        chunks_by_id={chunk.chunk_id: chunk for chunk in chunks},
        chunks_by_source=group_chunks_by_source(chunks),
    )


def load_index_chunk_catalog(settings: SftRunSettings) -> IndexChunkCatalog | None:
    if not settings.index_chunks_path:
        return None
    return read_index_chunk_catalog(settings.index_chunks_path)
