import logging
import os
import re
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from kant4.rag.indexing.contents import IndexContents
from kant4.rag.indexing.store import check_manifest_matches_index_name
from kant4.shared_model.errors import IndexNotReadyError, IngestError, InvalidInputError
from kant4.shared_model.types import Chunk, IndexManifest, RetrievedChunk

logger = logging.getLogger(__name__)

INDEX_FILE_SUFFIX = ".json"
TEMPORARY_FILE_SUFFIX = ".tmp"
INDEX_FILE_ENCODING = "utf-8"
INDEX_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class StoredIndex(BaseModel):
    model_config = ConfigDict(extra="forbid")

    manifest: IndexManifest | None
    chunks: list[Chunk]
    vectors: list[list[float]]


class JsonFileIndexStore:
    def __init__(self, index_directory: Path) -> None:
        self._index_directory = index_directory
        self._contents_by_name: dict[str, IndexContents] = {}

    def write_index(
        self,
        index_name: str,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
        manifest: IndexManifest,
    ) -> None:
        check_manifest_matches_index_name(index_name, manifest)
        contents = IndexContents(chunks, vectors)
        stored_index = StoredIndex(
            manifest=manifest,
            chunks=list(chunks),
            vectors=[list(vector) for vector in vectors],
        )
        self._write_stored_index(index_name, stored_index)
        self._contents_by_name[index_name] = contents

    def search_by_vector(
        self, index_name: str, query_vector: Sequence[float], limit: int
    ) -> list[RetrievedChunk]:
        return self._load_contents(index_name).rank_by_vector(query_vector, limit)

    def search_by_keywords(
        self, index_name: str, query_text: str, limit: int
    ) -> list[RetrievedChunk]:
        return self._load_contents(index_name).rank_by_keywords(query_text, limit)

    def read_manifest(self, index_name: str) -> IndexManifest | None:
        stored_index = self._read_stored_index(index_name)
        return None if stored_index is None else stored_index.manifest

    def _build_index_path(self, index_name: str) -> Path:
        if not INDEX_NAME_PATTERN.fullmatch(index_name):
            raise InvalidInputError(
                "색인 이름은 영문자·숫자로 시작하고 영문자·숫자·점·밑줄·하이픈만 쓴다"
            )
        return self._index_directory / f"{index_name}{INDEX_FILE_SUFFIX}"

    def _read_stored_index(self, index_name: str) -> StoredIndex | None:
        index_path = self._build_index_path(index_name)
        if not index_path.is_file():
            return None
        try:
            return StoredIndex.model_validate_json(
                index_path.read_text(encoding=INDEX_FILE_ENCODING)
            )
        except (OSError, UnicodeDecodeError, ValidationError) as error:
            raise IndexNotReadyError(
                f"색인 파일을 읽지 못했다: {index_path.name}. 색인을 다시 만든다"
            ) from error

    def _write_stored_index(self, index_name: str, stored_index: StoredIndex) -> None:
        index_path = self._build_index_path(index_name)
        temporary_path = index_path.with_name(index_path.name + TEMPORARY_FILE_SUFFIX)
        try:
            index_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path.write_text(
                stored_index.model_dump_json(), encoding=INDEX_FILE_ENCODING
            )
            os.replace(temporary_path, index_path)
        except OSError as error:
            self._discard_temporary_file(temporary_path)
            raise IngestError(f"색인 파일을 쓰지 못했다: {index_path.name}") from error

    def _discard_temporary_file(self, temporary_path: Path) -> None:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError as error:
            logger.warning(
                "색인 임시 파일을 지우지 못했다 action=discard_index_temporary_file "
                "error=%s file=%s",
                type(error).__name__,
                temporary_path.name,
            )

    def _load_contents(self, index_name: str) -> IndexContents:
        loaded_contents = self._contents_by_name.get(index_name)
        if loaded_contents is not None:
            return loaded_contents
        stored_index = self._read_stored_index(index_name)
        if stored_index is None:
            raise IndexNotReadyError(f"색인 파일이 없다: {index_name}")
        contents = IndexContents(stored_index.chunks, stored_index.vectors)
        self._contents_by_name[index_name] = contents
        return contents
