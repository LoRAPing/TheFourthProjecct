from collections.abc import Sequence

from kant4.shared_model.errors import OutputInvalidError
from kant4.shared_model.types import Citation, ContextItem


class CitationMapper:
    def map_citations(
        self, source_ids: Sequence[str], context_items: Sequence[ContextItem]
    ) -> list[Citation]:
        items_by_source_id = {item.source_id: item for item in context_items}
        citations: list[Citation] = []
        for source_id in source_ids:
            item = items_by_source_id.get(source_id)
            if item is None:
                raise OutputInvalidError(f"이번 문맥에 없는 source_id: {source_id}")
            citations.append(
                Citation(
                    source_id=source_id,
                    book_id=item.chunk.doc_id,
                    file_name=item.chunk.source,
                    page=item.chunk.pages[0] if item.chunk.pages else None,
                )
            )
        return citations
