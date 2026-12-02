from collections.abc import Sequence

from kant4.shared_model.types import Chunk, RetrievedChunk


def build_ranked_chunks(
    scored_chunks: Sequence[tuple[Chunk, float]], limit: int
) -> list[RetrievedChunk]:
    ordered_chunks = sorted(
        scored_chunks, key=lambda pair: (-pair[1], pair[0].chunk_id)
    )[:limit]
    return [
        RetrievedChunk(rank=rank, score=score, chunk=chunk)
        for rank, (chunk, score) in enumerate(ordered_chunks, start=1)
    ]
