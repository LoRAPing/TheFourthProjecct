import re
from dataclasses import dataclass
from pathlib import Path

from kant4.shared_model.errors import IngestError
from kant4.shared_model.types import IngestFailure, SourceDocument

DOCUMENT_FILE_PATTERN = "*.md"
DOCUMENT_FILE_ENCODING = "utf-8-sig"
PARSE_STAGE = "parse"
TITLE_LINE_PREFIX = "# "
FRAGMENT_LINE_PATTERN = re.compile(r"^\(doc_id .*조각 \d+개\)$")


@dataclass(frozen=True)
class DocumentReadResult:
    documents: list[SourceDocument]
    failures: list[IngestFailure]


def drop_leading_blank_lines(lines: list[str]) -> list[str]:
    first_content_index = 0
    while first_content_index < len(lines) and not lines[first_content_index].strip():
        first_content_index += 1
    return lines[first_content_index:]


def strip_document_header(text: str) -> str:
    lines = drop_leading_blank_lines(text.splitlines())
    if lines and lines[0].startswith(TITLE_LINE_PREFIX):
        lines = drop_leading_blank_lines(lines[1:])
        if lines and FRAGMENT_LINE_PATTERN.match(lines[0].strip()):
            lines = lines[1:]
    return "\n".join(lines).strip()


def read_document_file(file_path: Path) -> SourceDocument:
    text = file_path.read_text(encoding=DOCUMENT_FILE_ENCODING)
    return SourceDocument(
        doc_id=file_path.stem, source=file_path.name, text=strip_document_header(text)
    )


class DocumentFileReader:
    def read_documents(self, documents_dir: Path) -> DocumentReadResult:
        if not documents_dir.is_dir():
            raise IngestError(
                f"문서 폴더가 없다: {documents_dir}. DOCUMENTS_DIR 설정을 확인한다"
            )
        documents: list[SourceDocument] = []
        failures: list[IngestFailure] = []
        for file_path in sorted(documents_dir.glob(DOCUMENT_FILE_PATTERN)):
            if not file_path.is_file():
                continue
            try:
                documents.append(read_document_file(file_path))
            except (OSError, UnicodeDecodeError) as error:
                failures.append(
                    IngestFailure(
                        doc_id=file_path.stem,
                        stage=PARSE_STAGE,
                        reason=f"문서를 읽지 못했다 ({type(error).__name__})",
                    )
                )
        return DocumentReadResult(documents=documents, failures=failures)
