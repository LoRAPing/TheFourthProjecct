from datetime import datetime
from pathlib import Path
from typing import Annotated

from pydantic import Field, JsonValue

from kant4.shared_model.types.base import ContractModel

PageNumber = Annotated[int, Field(ge=1)]


class SourceDocument(ContractModel):
    doc_id: str
    source: str
    text: str


class Chunk(ContractModel):
    chunk_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    source: str
    title: str | None = None
    pages: tuple[PageNumber, ...] | None = None
    text: str
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class IngestFailure(ContractModel):
    doc_id: str
    stage: str
    reason: str


class IndexProgress(ContractModel):
    stage: str
    done: int = Field(ge=0)
    total: int = Field(ge=0)


class IndexBuildRequest(ContractModel):
    documents_dir: Path
    index_name: str = Field(min_length=1)
    rebuild: bool = False
    params: dict[str, JsonValue] = Field(default_factory=dict)


class IndexManifest(ContractModel):
    index_name: str
    embedder_id: str
    embedding_dim: int = Field(ge=1)
    document_count: int = Field(ge=0)
    chunk_count: int = Field(ge=0)
    fingerprint: str = Field(min_length=1)
    max_chunk_tokens: int = Field(ge=1)
    created_at: datetime
    params: dict[str, JsonValue] = Field(default_factory=dict)
    failures: list[IngestFailure] = Field(default_factory=list[IngestFailure])
