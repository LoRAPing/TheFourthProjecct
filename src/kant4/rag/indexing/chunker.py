import re
from collections.abc import Callable
from dataclasses import dataclass

from kant4.shared_model.errors import IngestError, InvalidInputError
from kant4.shared_model.types import Chunk, SourceDocument

HEADING_PATTERN = re.compile(r"#{1,6}\s")
TABLE_LINE_PREFIX = "|"
ESCAPED_TABLE_LINE_SUFFIX = "\\|"
UNESCAPED_CELL_BOUNDARY_PATTERN = re.compile(r"(?<!\\)\|")
TABLE_SEPARATOR_ROW_PATTERN = re.compile(r"\|[\s:]*-[\s:|-]*\|?\s*")
HEADER_REPEAT_MAX_SHARE = 2
HEADING_LEVEL = 0
BLANK_LINE_LEVEL = 1
BLOCK_LEVEL = 2
SENTENCE_LEVEL = 3
CLAUSE_LEVEL = 4
LEVEL_SEPARATORS = ("\n\n", "\n\n", "\n", " ", " ")
CLAUSE_BOUNDARY_PATTERN = re.compile(r"(?<=[,;])\s+")
BLANK_LINE_PATTERN = re.compile(r"\n(?:[ \t]*\n)+")
SENTENCE_BOUNDARY_PATTERN = re.compile(
    r"(?<=<br>)\s*|(?<=<br/>)\s*|(?<=<br />)\s*|(?<=[.!?])\s+"
)


@dataclass(frozen=True)
class EmbeddingTokenLimit:
    count_tokens: Callable[[str], int]
    max_tokens: int


def trim_piece(piece: str) -> str:
    lines = piece.split("\n")
    while lines and not lines[0].strip():
        lines.pop(0)
    return "\n".join(lines).rstrip()


def keep_non_blank_pieces(pieces: list[str]) -> list[str]:
    trimmed_pieces = [trim_piece(piece) for piece in pieces]
    return [piece for piece in trimmed_pieces if piece]


def is_heading_line(line: str) -> bool:
    return HEADING_PATTERN.match(line) is not None


def is_table_line(line: str) -> bool:
    return line.startswith(TABLE_LINE_PREFIX)


def is_table_text(text: str) -> bool:
    lines = [line for line in text.split("\n") if line.strip()]
    return bool(lines) and all(is_table_line(line) for line in lines)


def split_before_headings(text: str) -> list[str]:
    line_groups: list[list[str]] = [[]]
    for line in text.split("\n"):
        group_has_content = any(group_line.strip() for group_line in line_groups[-1])
        if is_heading_line(line) and group_has_content:
            line_groups.append([])
        line_groups[-1].append(line)
    return keep_non_blank_pieces(["\n".join(group) for group in line_groups])


def split_on_blank_lines(text: str) -> list[str]:
    return keep_non_blank_pieces(BLANK_LINE_PATTERN.split(text))


def split_into_blocks(text: str) -> list[str]:
    blocks: list[list[str]] = []
    previous_is_table_line = False
    for line in text.split("\n"):
        current_is_table_line = is_table_line(line)
        if current_is_table_line and previous_is_table_line:
            blocks[-1].append(line)
        else:
            blocks.append([line])
        previous_is_table_line = current_is_table_line
    return keep_non_blank_pieces(["\n".join(block) for block in blocks])


def split_table_header_and_rows(
    table_lines: list[str],
) -> tuple[list[str], list[str]]:
    has_separator_row = len(table_lines) > 1 and bool(
        TABLE_SEPARATOR_ROW_PATTERN.fullmatch(table_lines[1])
    )
    header_line_count = 2 if has_separator_row else 0
    return table_lines[:header_line_count], table_lines[header_line_count:]


def split_row_into_cells(row_line: str) -> list[str]:
    stripped_line = row_line.strip()
    if not (
        stripped_line.startswith(TABLE_LINE_PREFIX)
        and stripped_line.endswith(TABLE_LINE_PREFIX)
        and not stripped_line.endswith(ESCAPED_TABLE_LINE_SUFFIX)
    ):
        return []
    return UNESCAPED_CELL_BOUNDARY_PATTERN.split(stripped_line[1:-1])


def join_cells_into_row(cells: list[str]) -> str:
    return TABLE_LINE_PREFIX + TABLE_LINE_PREFIX.join(cells) + TABLE_LINE_PREFIX


def is_splittable_table_row(row_line: str) -> bool:
    return "\n" not in row_line.strip() and len(split_row_into_cells(row_line)) > 1


def pick_aligned_header_cell_rows(
    header_lines: list[str], cell_count: int
) -> list[list[str]]:
    header_cell_rows = [split_row_into_cells(line) for line in header_lines]
    if any(len(header_cells) != cell_count for header_cells in header_cell_rows):
        return []
    return header_cell_rows


def build_cell_fragment(
    header_cell_rows: list[list[str]], cells: list[str], start: int, end: int
) -> str:
    header_rows = [
        join_cells_into_row(header_cells[start:end])
        for header_cells in header_cell_rows
    ]
    return "\n".join([*header_rows, join_cells_into_row(cells[start:end])])


def split_into_clauses(text: str) -> list[str]:
    return keep_non_blank_pieces(CLAUSE_BOUNDARY_PATTERN.split(text))


def split_into_sentences(text: str) -> list[str]:
    return keep_non_blank_pieces(SENTENCE_BOUNDARY_PATTERN.split(text))


PIECE_SPLITTERS: tuple[Callable[[str], list[str]], ...] = (
    split_before_headings,
    split_on_blank_lines,
    split_into_blocks,
    split_into_sentences,
    split_into_clauses,
)


def extract_heading_titles(text: str) -> list[str]:
    return [
        line.lstrip("#").strip() for line in text.split("\n") if is_heading_line(line)
    ]


def build_chunks(document: SourceDocument, chunk_texts: list[str]) -> list[Chunk]:
    chunks: list[Chunk] = []
    section_title: str | None = None
    for sequence_number, chunk_text in enumerate(chunk_texts):
        heading_titles = extract_heading_titles(chunk_text)
        starts_with_heading = is_heading_line(chunk_text.split("\n", 1)[0])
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
        self,
        count_tokens: Callable[[str], int],
        max_chunk_tokens: int,
        target_chunk_tokens: int | None = None,
        embedding_limit: EmbeddingTokenLimit | None = None,
    ) -> None:
        if max_chunk_tokens < 1:
            raise InvalidInputError("최대 청크 토큰은 1 이상이어야 한다")
        target_tokens = (
            max_chunk_tokens if target_chunk_tokens is None else target_chunk_tokens
        )
        if not 1 <= target_tokens <= max_chunk_tokens:
            raise InvalidInputError(
                "목표 청크 토큰은 1 이상이고 최대 청크 토큰 이하여야 한다"
            )
        self._count_tokens = count_tokens
        self._max_chunk_tokens = max_chunk_tokens
        self._target_chunk_tokens = target_tokens
        self._embedding_limit = embedding_limit

    @property
    def max_chunk_tokens(self) -> int:
        return self._max_chunk_tokens

    def split_document(self, document: SourceDocument) -> list[Chunk]:
        text = trim_piece(document.text)
        if not text:
            return []
        chunk_texts = self._split_text(text, HEADING_LEVEL, document.doc_id)
        return build_chunks(document, chunk_texts)

    def _split_text(
        self, text: str, level: int, doc_id: str, allow_cell_split: bool = True
    ) -> list[str]:
        exceeded_message = self._find_exceeded_limit_message(text)
        if not exceeded_message:
            return [text]
        if is_table_text(text) and len(text.split("\n")) > 1:
            return self._split_table(text, doc_id)
        if (
            level == SENTENCE_LEVEL
            and allow_cell_split
            and self._needs_cell_split(text, doc_id)
        ):
            return self._split_row_by_cells(split_row_into_cells(text), [], doc_id)
        if level > CLAUSE_LEVEL:
            raise IngestError(
                f"문서 {doc_id}: 더 나눌 수 없는 한 문장이 청크 한도를 넘는다 "
                f"({exceeded_message}). "
                "원문을 나누거나 한도를 올린다"
            )
        pieces = PIECE_SPLITTERS[level](text)
        if len(pieces) == 1:
            return self._split_text(pieces[0], level + 1, doc_id, allow_cell_split)
        small_pieces = [
            small_piece
            for piece in pieces
            for small_piece in self._split_text(
                piece, level + 1, doc_id, allow_cell_split
            )
        ]
        return self._merge_pieces(small_pieces, LEVEL_SEPARATORS[level])

    def _split_table(self, table_text: str, doc_id: str) -> list[str]:
        header_lines, row_lines = split_table_header_and_rows(table_text.split("\n"))
        repeated_header_lines = self._pick_repeated_header_lines(
            header_lines, row_lines, doc_id
        )
        if not repeated_header_lines:
            row_lines = [*header_lines, *row_lines]
        fragments: list[str] = []
        current_rows: list[str] = []
        for row_line in row_lines:
            if self._is_row_too_long_with_header(repeated_header_lines, row_line):
                fragments.extend(self._flush_rows(repeated_header_lines, current_rows))
                current_rows = []
                fragments.extend(
                    self._split_long_row(repeated_header_lines, row_line, doc_id)
                )
                continue
            candidate_rows = [*current_rows, row_line]
            candidate_text = "\n".join([*repeated_header_lines, *candidate_rows])
            if current_rows and self._exceeds_target(candidate_text):
                fragments.extend(self._flush_rows(repeated_header_lines, current_rows))
                candidate_rows = [row_line]
            current_rows = candidate_rows
        fragments.extend(self._flush_rows(repeated_header_lines, current_rows))
        return fragments

    def _pick_repeated_header_lines(
        self, header_lines: list[str], row_lines: list[str], doc_id: str
    ) -> list[str]:
        header_tokens = self._count_tokens("\n".join(header_lines))
        if header_tokens * HEADER_REPEAT_MAX_SHARE > self._max_chunk_tokens:
            return []
        if any(
            self._is_row_too_long_with_header(header_lines, row_line)
            and not self._needs_cell_split(row_line, doc_id)
            for row_line in row_lines
        ):
            return []
        return header_lines

    def _split_long_row(
        self, header_lines: list[str], row_line: str, doc_id: str
    ) -> list[str]:
        if header_lines and self._needs_cell_split(row_line, doc_id):
            return self._split_row_by_cells(
                split_row_into_cells(row_line), header_lines, doc_id
            )
        return self._split_text(row_line, SENTENCE_LEVEL, doc_id)

    def _needs_cell_split(self, row_line: str, doc_id: str) -> bool:
        if not is_splittable_table_row(row_line):
            return False
        try:
            self._split_text(row_line, SENTENCE_LEVEL, doc_id, allow_cell_split=False)
        except IngestError:
            return True
        return False

    def _split_row_by_cells(
        self, cells: list[str], header_lines: list[str], doc_id: str
    ) -> list[str]:
        header_cell_rows = pick_aligned_header_cell_rows(header_lines, len(cells))
        fragments: list[str] = []
        start = 0
        for index, cell in enumerate(cells):
            single_cell_fragment = build_cell_fragment(
                header_cell_rows, cells, index, index + 1
            )
            if self._find_exceeded_limit_message(single_cell_fragment):
                fragments.extend(
                    self._flush_cells(header_cell_rows, cells, start, index)
                )
                start = index + 1
                fragments.extend(self._split_text(cell.strip(), SENTENCE_LEVEL, doc_id))
                continue
            candidate_fragment = build_cell_fragment(
                header_cell_rows, cells, start, index + 1
            )
            if start < index and self._exceeds_target(candidate_fragment):
                fragments.extend(
                    self._flush_cells(header_cell_rows, cells, start, index)
                )
                start = index
        fragments.extend(self._flush_cells(header_cell_rows, cells, start, len(cells)))
        return fragments

    def _flush_cells(
        self,
        header_cell_rows: list[list[str]],
        cells: list[str],
        start: int,
        end: int,
    ) -> list[str]:
        if start >= end:
            return []
        return [build_cell_fragment(header_cell_rows, cells, start, end)]

    def _is_row_too_long_with_header(
        self, header_lines: list[str], row_line: str
    ) -> bool:
        row_with_header = "\n".join([*header_lines, row_line])
        return bool(self._find_exceeded_limit_message(row_with_header))

    def _find_exceeded_limit_message(self, text: str) -> str:
        chunk_tokens = self._count_tokens(text)
        if chunk_tokens > self._max_chunk_tokens:
            return f"청크 기준 {chunk_tokens} > {self._max_chunk_tokens} 토큰"
        if self._embedding_limit is None:
            return ""
        embedding_tokens = self._embedding_limit.count_tokens(text)
        if embedding_tokens > self._embedding_limit.max_tokens:
            return (
                f"임베더 기준 {embedding_tokens} > "
                f"{self._embedding_limit.max_tokens} 토큰"
            )
        return ""

    def _exceeds_target(self, text: str) -> bool:
        if self._count_tokens(text) > self._target_chunk_tokens:
            return True
        if self._embedding_limit is None:
            return False
        return (
            self._embedding_limit.count_tokens(text) > self._embedding_limit.max_tokens
        )

    def _flush_rows(self, header_lines: list[str], row_lines: list[str]) -> list[str]:
        if not row_lines:
            return []
        return ["\n".join([*header_lines, *row_lines])]

    def _merge_pieces(self, pieces: list[str], separator: str) -> list[str]:
        merged_texts: list[str] = []
        current_text = ""
        for piece in pieces:
            candidate_text = (
                f"{current_text}{separator}{piece}" if current_text else piece
            )
            if current_text and self._exceeds_target(candidate_text):
                merged_texts.append(current_text)
                current_text = piece
            else:
                current_text = candidate_text
        if current_text:
            merged_texts.append(current_text)
        return merged_texts
