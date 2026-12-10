from kant4.rag.indexing import IndexStore
from kant4.shared_model.types import RetrievedChunk


class Bm25Searcher:
    def __init__(self, store: IndexStore, index_name: str) -> None:
        self._store = store
        self._index_name = index_name

    def search_chunks(self, query: str, limit: int) -> list[RetrievedChunk]:
        return self._store.search_by_keywords(self._index_name, query, limit)
