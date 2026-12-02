import re
from collections.abc import Callable

from kant4.shared_model.errors import IngestError, InvalidInputError
from kant4.shared_model.types import Chunk, SourceDocument

HEADING_PREFIX = "###"
HEADING_LEVEL = 0
BLANK_LINE_LEVEL = 1
LINE_LEVEL = 2
SENTENCE_LEVEL = 3
LEVEL_SEPARATORS = ("\n\n", "\n\n", "\n", " ")
BLANK_LINE_PATTERN = re.compile(r"\n(?:[ \t]*\n)+")
SENTENCE_BOUNDARY_PATTERN = re.compile(r"(?<=<br>)\s*|(?<=[.!?])\s+")


def trim_piece(piece: str) -> str:
    lines = piece.split("\n")
    while lines and not lines[0].strip():
        lines.pop(0)
    return "\n".join(lines).rstrip()


def keep_non_blank_pieces(pieces: list[str]) -> list[str]:
    trimmed_pieces = [trim_piece(piece) for piece in pieces]
    return [piece for piece in trimmed_pieces if piece]


def split_before_headings(text: str) -> list[str]:
    line_groups: list[list[str]] = [[]]
    for line in text.split("\n"):
        group_has_content = any(group_line.strip() for group_line in line_groups[-1])
        if line.startswith(HEADING_PREFIX) and group_has_content:
            line_groups.append([])
        line_groups[-1].append(line)
    return keep_non_blank_pieces(["\n".join(group) for group in line_groups])


def split_on_blank_lines(text: str) -> list[str]:
    return keep_non_blank_pieces(BLANK_LINE_PATTERN.split(text))


def split_into_lines(text: str) -> list[str]:
    return keep_non_blank_pieces(text.split("\n"))


def split_into_sentences(text: str) -> list[str]:
    return keep_non_blank_pieces(SENTENCE_BOUNDARY_PATTERN.split(text))


PIECE_SPLITTERS: tuple[Callable[[str], list[str]], ...] = (
    split_before_headings,
    split_on_blank_lines,
    split_into_lines,
    split_into_sentences,
)


def extract_heading_titles(text: str) -> list[str]:
    return [
        line.lstrip("#").strip()
        for line in text.split("\n")
        if line.startswith(HEADING_PREFIX)
    ]


def build_chunks(document: SourceDocument, chunk_texts: list[str]) -> list[Chunk]:
    chunks: list[Chunk] = []
    section_title: str | None = None
    for sequence_number, chunk_text in enumerate(chunk_texts):
        heading_titles = extract_heading_titles(chunk_text)
        starts_with_heading = chunk_text.startswith(HEADING_PREFIX)
        chunk_title = heading_titles[0] if starts_with_heading else section_title
        section_title = heading_titles[-1] if heading_titles else section_title
        chunks.append(
            Chunk(
                chunk_id=f"{document.doc_id}#{sequence_number}",
                doc_id=document.doc_id,
                source=document.source,
                title=chunk_title or None,
                text=chunk_text,
            )
        )
    return chunks


class DocumentChunker:
    def __init__(
        self, count_tokens: Callable[[str], int], max_chunk_tokens: int
    ) -> None:
        if max_chunk_tokens < 1:
            raise InvalidInputError("최대 청크 토큰은 1 이상이어야 한다")
        self._count_tokens = count_tokens
        self._max_chunk_tokens = max_chunk_tokens

    def split_document(self, document: SourceDocument) -> list[Chunk]:
        text = trim_piece(document.text)
        if not text:
            return []
        chunk_texts = self._split_text(text, HEADING_LEVEL, document.doc_id)
        return build_chunks(document, chunk_texts)

    def _split_text(self, text: str, level: int, doc_id: str) -> list[str]:
        token_count = self._count_tokens(text)
        if token_count <= self._max_chunk_tokens:
            return [text]
        if level > SENTENCE_LEVEL:
            raise IngestError(
                f"문서 {doc_id}: 더 나눌 수 없는 한 문장이 청크 한도를 넘는다 "
                f"({token_count} > {self._max_chunk_tokens} 토큰). "
                "원문을 나누거나 한도를 올린다"
            )
        pieces = PIECE_SPLITTERS[level](text)
        if len(pieces) == 1:
            return self._split_text(pieces[0], level + 1, doc_id)
        small_pieces = [
            small_piece
            for piece in pieces
            for small_piece in self._split_text(piece, level + 1, doc_id)
        ]
        return self._merge_pieces(small_pieces, LEVEL_SEPARATORS[level])

    def _merge_pieces(self, pieces: list[str], separator: str) -> list[str]:
        merged_texts: list[str] = []
        current_text = ""
        for piece in pieces:
            candidate_text = (
                f"{current_text}{separator}{piece}" if current_text else piece
            )
            if current_text and self._count_tokens(candidate_text) > (
                self._max_chunk_tokens
            ):
                merged_texts.append(current_text)
                current_text = piece
            else:
                current_text = candidate_text
        if current_text:
            merged_texts.append(current_text)
        return merged_texts
