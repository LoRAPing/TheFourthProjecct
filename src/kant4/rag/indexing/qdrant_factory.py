import math

from qdrant_client import QdrantClient

from kant4.rag.indexing.errors import QdrantClientCreationError, wrap_qdrant_errors
from kant4.rag.indexing.qdrant_store import QdrantIndexStore

CREATE_CLIENT_ACTION = "create_qdrant_client"


def create_qdrant_index_store(url: str, timeout_seconds: float) -> QdrantIndexStore:
    request_timeout_seconds = math.ceil(timeout_seconds)
    with wrap_qdrant_errors(QdrantClientCreationError, CREATE_CLIENT_ACTION, None):
        client = QdrantClient(
            url=url, timeout=request_timeout_seconds, check_compatibility=False
        )
    return QdrantIndexStore(client, request_timeout_seconds)
