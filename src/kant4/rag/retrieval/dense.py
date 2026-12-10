from kant4.rag.indexing import IndexStore
from kant4.shared_model.errors import ModelCallError, RetrievalError
from kant4.shared_model.interfaces import Embedder
from kant4.shared_model.types import RetrievedChunk


class DenseSearcher:
    def __init__(self, embedder: Embedder, store: IndexStore, index_name: str) -> None:
        self._embedder = embedder
        self._store = store
        self._index_name = index_name

    def search_chunks(self, query: str, limit: int) -> list[RetrievedChunk]:
        try:
            query_vector = self._embedder.embed_query(query)
        except ModelCallError as error:
            raise RetrievalError(
                "질문 임베딩 호출에 실패했다. 임베딩 모델 서버 상태를 확인한다"
            ) from error
        return self._store.search_by_vector(self._index_name, query_vector, limit)
