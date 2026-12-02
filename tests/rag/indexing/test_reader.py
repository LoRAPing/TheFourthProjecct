from pathlib import Path

import pytest

from kant4.rag.indexing import DocumentFileReader
from kant4.rag.indexing.reader import strip_document_header
from kant4.shared_model.errors import IngestError
from tests.rag.builders import FIXTURE_DOCUMENT_COUNT, FIXTURE_DOCUMENTS_DIR

HEADER = "# 가나전자 | 주식소각결정\n\n(doc_id 76001 ~ 101001, 조각 1개)\n\n"


def test_read_documents_reads_every_markdown_file_in_name_order() -> None:
    result = DocumentFileReader().read_documents(FIXTURE_DOCUMENTS_DIR)
    assert len(result.documents) == FIXTURE_DOCUMENT_COUNT
    assert result.failures == []
    assert [document.source for document in result.documents] == sorted(
        document.source for document in result.documents
    )


def test_read_documents_uses_file_name_without_suffix_as_doc_id() -> None:
    result = DocumentFileReader().read_documents(FIXTURE_DOCUMENTS_DIR)
    first_document = result.documents[0]
    assert first_document.doc_id == "가나전자_주식소각결정"
    assert first_document.source == "가나전자_주식소각결정.md"


def test_read_documents_removes_title_and_fragment_lines() -> None:
    result = DocumentFileReader().read_documents(FIXTURE_DOCUMENTS_DIR)
    for document in result.documents:
        assert not document.text.startswith("# ")
        assert "(doc_id" not in document.text
    assert result.documents[0].text.startswith("### 1. 소각할 주식의 종류와 수")


def test_read_documents_ignores_other_extensions_and_directories(
    tmp_path: Path,
) -> None:
    (tmp_path / "keep.md").write_text("본문", encoding="utf-8")
    (tmp_path / "skip.txt").write_text("본문", encoding="utf-8")
    (tmp_path / "folder.md").mkdir()
    result = DocumentFileReader().read_documents(tmp_path)
    assert [document.doc_id for document in result.documents] == ["keep"]
    assert result.failures == []


def test_read_documents_reports_unreadable_document_instead_of_skipping(
    tmp_path: Path,
) -> None:
    (tmp_path / "good.md").write_text("본문", encoding="utf-8")
    (tmp_path / "broken.md").write_bytes(b"\xff\xfe\xfa invalid utf-8 \x80")
    result = DocumentFileReader().read_documents(tmp_path)
    assert [document.doc_id for document in result.documents] == ["good"]
    assert len(result.failures) == 1
    assert result.failures[0].doc_id == "broken"
    assert result.failures[0].stage == "parse"
    assert "UnicodeDecodeError" in result.failures[0].reason


def test_read_documents_accepts_byte_order_mark_and_windows_newlines(
    tmp_path: Path,
) -> None:
    (tmp_path / "doc.md").write_bytes(
        "﻿# 제목\r\n\r\n본문 첫 줄\r\n본문 둘째 줄\r\n".encode()
    )
    result = DocumentFileReader().read_documents(tmp_path)
    assert result.documents[0].text == "본문 첫 줄\n본문 둘째 줄"


def test_read_documents_returns_nothing_for_folder_without_markdown(
    tmp_path: Path,
) -> None:
    result = DocumentFileReader().read_documents(tmp_path)
    assert result.documents == []
    assert result.failures == []


def test_read_documents_raises_ingest_error_for_missing_folder(tmp_path: Path) -> None:
    with pytest.raises(IngestError, match="문서 폴더가 없다"):
        DocumentFileReader().read_documents(tmp_path / "missing")


@pytest.mark.parametrize(
    ("raw_text", "expected_text"),
    [
        (HEADER + "본문", "본문"),
        ("# 제목\n본문", "본문"),
        ("\n\n" + HEADER + "### 소제목\n- 값", "### 소제목\n- 값"),
        ("본문만 있다", "본문만 있다"),
        ("## 둘째 수준 제목\n본문", "## 둘째 수준 제목\n본문"),
        ("# 제목\n\n(doc_id 1 ~ 2, 조각 3개)", ""),
        ("# 제목\n\n(일반 괄호 문장)\n본문", "(일반 괄호 문장)\n본문"),
        ("", ""),
    ],
)
def test_strip_document_header_removes_only_title_and_fragment_lines(
    raw_text: str, expected_text: str
) -> None:
    assert strip_document_header(raw_text) == expected_text
