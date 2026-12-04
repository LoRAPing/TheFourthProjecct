from dataclasses import dataclass
from typing import Literal, TypedDict

from kant4.shared_model.types import Chunk

SourceStatus = Literal[
    "index_chunk_id",
    "index_chunk_text",
    "index_file_name_only",
    "index_chunk_conflict",
    "row_unconfirmed",
    "derived_unconfirmed",
]

EVIDENCE_CONFIRMED_SOURCE_STATUSES: frozenset[SourceStatus] = frozenset(
    {"index_chunk_id", "index_chunk_text"}
)
UNCONFIRMED_SOURCE_STATUSES: frozenset[SourceStatus] = frozenset(
    {"row_unconfirmed", "derived_unconfirmed"}
)


@dataclass(frozen=True)
class SourceCheck:
    status: SourceStatus
    source: str
    index_chunk: Chunk | None = None
    unconfirmed_reason: str | None = None


class SourceStatusRow(TypedDict):
    row_number: int
    source: str
    status: SourceStatus
    included: bool


class SourceStatusCounts(TypedDict):
    index_chunk_id: int
    index_chunk_text: int
    index_file_name_only: int
    index_chunk_conflict: int
    row_unconfirmed: int
    derived_unconfirmed: int
