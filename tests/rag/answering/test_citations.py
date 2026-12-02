import pytest

from kant4.rag.answering import CitationMapper
from kant4.shared_model.errors import OutputInvalidError
from kant4.shared_model.types import Citation, ContextItem
from tests.rag.builders import build_chunk

ITEMS = [
    ContextItem(source_id="S1", chunk=build_chunk("doc-1#0", "본문 하나")),
    ContextItem(source_id="S2", chunk=build_chunk("doc-2#3", "본문 둘", pages=(4, 5))),
]


def test_map_citations_copies_doc_id_source_and_first_page() -> None:
    citations = CitationMapper().map_citations(["S2"], ITEMS)
    assert citations == [
        Citation(source_id="S2", book_id="doc-2", file_name="doc-2.md", page=4)
    ]


def test_map_citations_leaves_page_empty_when_chunk_has_no_pages() -> None:
    citations = CitationMapper().map_citations(["S1"], ITEMS)
    assert citations == [
        Citation(source_id="S1", book_id="doc-1", file_name="doc-1.md", page=None)
    ]


def test_map_citations_keeps_the_order_of_given_source_ids() -> None:
    citations = CitationMapper().map_citations(["S2", "S1"], ITEMS)
    assert [citation.source_id for citation in citations] == ["S2", "S1"]


def test_map_citations_returns_empty_list_for_no_source_ids() -> None:
    assert CitationMapper().map_citations([], ITEMS) == []


def test_map_citations_rejects_source_id_missing_from_context() -> None:
    with pytest.raises(OutputInvalidError, match="S3"):
        CitationMapper().map_citations(["S1", "S3"], ITEMS)
