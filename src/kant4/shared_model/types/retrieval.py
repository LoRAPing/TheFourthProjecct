from enum import StrEnum

from pydantic import Field

from kant4.shared_model.types.base import ContractModel
from kant4.shared_model.types.index import Chunk


class RetrievalMode(StrEnum):
    NAIVE = "naive"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


class RetrievalRequest(ContractModel):
    query: str = Field(min_length=1)
    mode: RetrievalMode
    k: int = Field(ge=1, le=50)


class RetrievedChunk(ContractModel):
    rank: int = Field(ge=1)
    score: float
    chunk: Chunk


class RetrievalResult(ContractModel):
    mode: RetrievalMode
    k: int
    chunks: list[RetrievedChunk]
    latency_ms: float | None = None
