import pytest

from kant4.model_client.transports import count_whitespace_tokens
from kant4.rag.indexing import DocumentChunker
from kant4.rag.indexing.chunker import split_row_into_cells
from kant4.shared_model.errors import IngestError, InvalidInputError
from kant4.shared_model.types import SourceDocument

SMALL_LIMIT = 12
MERGE_LIMIT = 25
MERGED_CHUNK_COUNT = 2
HUGE_LIMIT = 10_000
SENTENCE_LIMIT = 6
ROW_LIMIT = 8

SECTIONED_TEXT = (
    "### 첫째 항목\n- 값 하나 둘\n- 값 셋 넷\n\n"
    "### 둘째 항목\n- 값 다섯 여섯\n- 값 일곱 여덟\n\n"
    "### 셋째 항목\n- 값 아홉 열"
)
TABLE_TEXT = (
    "표 앞 설명 문장입니다\n\n"
    "| 열A | 열B | 열C |\n| --- | --- | --- |\n"
    "| 가 | 나 | 다 |\n| 라 | 마 | 바 |\n| 사 | 아 | 자 |\n| 차 | 카 | 타 |"
)
SENTENCE_LINE = (
    "첫째 문장 입니다. 둘째 문장 입니다. 셋째 문장 입니다. 넷째 문장 입니다."
)
BREAK_TAG_ROW = (
    "| 항목 | 첫째 줄 내용<br>둘째 줄 내용<br>셋째 줄 내용<br>넷째 줄 내용 |"
)


def build_document(text: str, doc_id: str = "doc-1") -> SourceDocument:
    return SourceDocument(doc_id=doc_id, source=f"{doc_id}.md", text=text)


def build_chunker(limit: int, target: int | None = None) -> DocumentChunker:
    return DocumentChunker(count_whitespace_tokens, limit, target)


def collect_content_lines(texts: list[str]) -> list[str]:
    return [line for text in texts for line in text.split("\n") if line.strip()]


def test_split_document_keeps_small_document_in_one_chunk() -> None:
    chunks = build_chunker(HUGE_LIMIT).split_document(build_document(SECTIONED_TEXT))
    assert len(chunks) == 1
    assert chunks[0].text == SECTIONED_TEXT


def test_split_document_numbers_chunks_after_document_id() -> None:
    chunks = build_chunker(SMALL_LIMIT).split_document(
        build_document(SECTIONED_TEXT, doc_id="가나")
    )
    assert len(chunks) > 1
    assert [chunk.chunk_id for chunk in chunks] == [
        f"가나#{number}" for number in range(len(chunks))
    ]
    assert {chunk.doc_id for chunk in chunks} == {"가나"}
    assert {chunk.source for chunk in chunks} == {"가나.md"}


def test_split_document_returns_same_chunks_for_same_input() -> None:
    document = build_document(SECTIONED_TEXT + "\n\n" + TABLE_TEXT)
    first_chunks = build_chunker(SMALL_LIMIT).split_document(document)
    second_chunks = build_chunker(SMALL_LIMIT).split_document(document)
    assert first_chunks == second_chunks


def test_split_document_keeps_every_chunk_within_token_limit() -> None:
    document = build_document(SECTIONED_TEXT + "\n\n" + TABLE_TEXT)
    chunks = build_chunker(SMALL_LIMIT).split_document(document)
    assert all(count_whitespace_tokens(chunk.text) <= SMALL_LIMIT for chunk in chunks)


def test_split_document_loses_no_content_line_and_keeps_order() -> None:
    text = SECTIONED_TEXT + "\n\n" + TABLE_TEXT
    chunks = build_chunker(SMALL_LIMIT).split_document(build_document(text))
    assert collect_content_lines([chunk.text for chunk in chunks]) == (
        collect_content_lines([text])
    )


def test_split_document_prefers_heading_boundaries() -> None:
    chunks = build_chunker(SMALL_LIMIT).split_document(build_document(SECTIONED_TEXT))
    assert all(chunk.text.startswith("###") for chunk in chunks)
    for chunk in chunks:
        assert chunk.text.count("###") >= 1


def test_split_document_never_cuts_inside_a_table_row() -> None:
    chunks = build_chunker(SMALL_LIMIT).split_document(build_document(TABLE_TEXT))
    table_lines = [line for line in TABLE_TEXT.split("\n") if line.startswith("|")]
    chunk_lines = collect_content_lines([chunk.text for chunk in chunks])
    assert [line for line in chunk_lines if line.startswith("|")] == table_lines


def test_split_document_cuts_at_blank_line_before_splitting_rows() -> None:
    paragraphs = "첫 문단 줄 하나\n첫 문단 줄 둘\n\n둘째 문단 줄 하나\n둘째 문단 줄 둘"
    chunks = build_chunker(8).split_document(build_document(paragraphs))
    assert [chunk.text for chunk in chunks] == [
        "첫 문단 줄 하나\n첫 문단 줄 둘",
        "둘째 문단 줄 하나\n둘째 문단 줄 둘",
    ]


def test_split_document_merges_neighbouring_sections_while_they_fit() -> None:
    chunks = build_chunker(MERGE_LIMIT).split_document(build_document(SECTIONED_TEXT))
    assert len(chunks) == MERGED_CHUNK_COUNT
    assert "### 첫째 항목" in chunks[0].text
    assert "### 둘째 항목" in chunks[0].text
    assert chunks[1].text.startswith("### 셋째 항목")


def test_split_document_titles_chunks_with_their_section_heading() -> None:
    chunks = build_chunker(SMALL_LIMIT).split_document(build_document(SECTIONED_TEXT))
    assert chunks[0].title == "첫째 항목"
    assert chunks[-1].title == "셋째 항목"


def test_split_document_carries_section_title_into_continuation_chunk() -> None:
    long_section = "### 긴 항목\n" + "\n".join(
        f"- 줄 {number} 값" for number in range(8)
    )
    chunks = build_chunker(8).split_document(build_document(long_section))
    assert len(chunks) > 1
    assert {chunk.title for chunk in chunks} == {"긴 항목"}


def test_split_document_leaves_title_empty_without_heading() -> None:
    chunks = build_chunker(HUGE_LIMIT).split_document(build_document("제목 없는 본문"))
    assert chunks[0].title is None


def collect_words(texts: list[str]) -> list[str]:
    return [word for text in texts for word in text.split()]


def test_split_document_cuts_one_long_line_at_sentence_ends() -> None:
    chunks = build_chunker(SENTENCE_LIMIT).split_document(build_document(SENTENCE_LINE))
    assert [chunk.text for chunk in chunks] == [
        "첫째 문장 입니다. 둘째 문장 입니다.",
        "셋째 문장 입니다. 넷째 문장 입니다.",
    ]


def test_split_document_cuts_one_long_row_at_break_tags() -> None:
    chunks = build_chunker(ROW_LIMIT).split_document(build_document(BREAK_TAG_ROW))
    assert len(chunks) > 1
    assert all(count_whitespace_tokens(chunk.text) <= ROW_LIMIT for chunk in chunks)
    assert collect_words([chunk.text for chunk in chunks]) == (
        BREAK_TAG_ROW.replace("<br>", "<br> ").split()
    )
    assert all(chunk.text.rstrip().endswith("<br>") for chunk in chunks[:-1])


def test_split_document_keeps_every_word_when_cutting_a_long_line() -> None:
    chunks = build_chunker(SENTENCE_LIMIT).split_document(build_document(SENTENCE_LINE))
    assert collect_words([chunk.text for chunk in chunks]) == SENTENCE_LINE.split()


def test_split_document_returns_same_chunks_when_cutting_a_long_line() -> None:
    document = build_document(f"### 제목\n{SENTENCE_LINE}")
    first_chunks = build_chunker(SENTENCE_LIMIT).split_document(document)
    second_chunks = build_chunker(SENTENCE_LIMIT).split_document(document)
    assert first_chunks == second_chunks


def test_split_document_raises_ingest_error_when_one_sentence_exceeds_limit() -> None:
    document = build_document(
        "짧은 문장 입니다. 아주 긴 문장은 끊을 곳이 없어 한도를 넘습니다."
    )
    with pytest.raises(IngestError, match="한 문장"):
        build_chunker(5).split_document(document)


@pytest.mark.parametrize("blank_text", ["", "   ", "\n\n  \n"])
def test_split_document_returns_no_chunk_for_blank_document(blank_text: str) -> None:
    assert build_chunker(SMALL_LIMIT).split_document(build_document(blank_text)) == []


def test_split_document_raises_ingest_error_when_one_line_exceeds_limit() -> None:
    long_line = " ".join(f"단어{number}" for number in range(SMALL_LIMIT + 5))
    document = build_document(f"### 제목\n{long_line}", doc_id="긴줄문서")
    with pytest.raises(IngestError, match="긴줄문서") as raised:
        build_chunker(SMALL_LIMIT).split_document(document)
    assert str(SMALL_LIMIT) in raised.value.message


def test_split_document_raises_ingest_error_for_single_long_line_document() -> None:
    with pytest.raises(IngestError):
        build_chunker(3).split_document(build_document("하나 둘 셋 넷 다섯"))


def test_chunker_rejects_non_positive_limit() -> None:
    with pytest.raises(InvalidInputError):
        DocumentChunker(count_whitespace_tokens, 0)


TABLE_HEADER_LINES = ["| 열A | 열B |", "| --- | --- |"]
TABLE_LIMIT = 20
TARGET_LIMIT = 24
TARGET_TOKENS = 12
SECTION_WORD_COUNT = 12
WHOLE_SECTION_COUNT = 3


def build_table_text(row_count: int) -> str:
    row_lines = [f"| 값{number} | 내용{number} |" for number in range(row_count)]
    return "\n".join([*TABLE_HEADER_LINES, *row_lines])


def build_numbered_sections(section_count: int, word_count: int) -> str:
    words = " ".join(["단어"] * word_count)
    return "\n\n".join(f"### 제목{number}\n{words}" for number in range(section_count))


def test_split_document_keeps_table_within_limit_in_one_chunk() -> None:
    table_text = build_table_text(2)
    chunks = build_chunker(TABLE_LIMIT).split_document(
        build_document(f"앞 문장\n\n{table_text}")
    )
    assert any(chunk.text.endswith(table_text) for chunk in chunks)


def test_split_document_repeats_table_header_in_every_table_chunk() -> None:
    table_text = build_table_text(9)
    chunks = build_chunker(TABLE_LIMIT).split_document(build_document(table_text))
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.text.split("\n")[:2] == TABLE_HEADER_LINES
        assert count_whitespace_tokens(chunk.text) <= TABLE_LIMIT


def test_split_document_keeps_every_table_row_once_in_order() -> None:
    table_text = build_table_text(9)
    chunks = build_chunker(TABLE_LIMIT).split_document(build_document(table_text))
    row_lines = [
        line
        for chunk in chunks
        for line in chunk.text.split("\n")[len(TABLE_HEADER_LINES) :]
    ]
    assert row_lines == table_text.split("\n")[len(TABLE_HEADER_LINES) :]


def test_split_document_splits_table_without_repeating_oversized_header() -> None:
    chunks = build_chunker(SMALL_LIMIT).split_document(build_document(TABLE_TEXT))
    table_lines = [line for line in TABLE_TEXT.split("\n") if line.startswith("|")]
    chunk_lines = collect_content_lines([chunk.text for chunk in chunks])
    assert [line for line in chunk_lines if line.startswith("|")] == table_lines


def test_split_document_merges_sections_up_to_target_tokens() -> None:
    document = build_document(build_numbered_sections(6, SECTION_WORD_COUNT - 2))
    chunks = build_chunker(TARGET_LIMIT, TARGET_TOKENS).split_document(document)
    assert [chunk.text.count("###") for chunk in chunks] == [1, 1, 1, 1, 1, 1]
    chunks = build_chunker(TARGET_LIMIT, TARGET_LIMIT).split_document(document)
    assert [chunk.text.count("###") for chunk in chunks] == [2, 2, 2]


def test_split_document_keeps_piece_between_target_and_limit_whole() -> None:
    document = build_document(
        build_numbered_sections(WHOLE_SECTION_COUNT, SECTION_WORD_COUNT)
    )
    chunks = build_chunker(TARGET_LIMIT, TARGET_TOKENS).split_document(document)
    assert len(chunks) == WHOLE_SECTION_COUNT
    assert all(chunk.text.count("###") == 1 for chunk in chunks)


def test_split_document_defaults_target_to_limit() -> None:
    document = build_document(build_numbered_sections(6, SECTION_WORD_COUNT - 2))
    default_chunks = build_chunker(TARGET_LIMIT).split_document(document)
    explicit_chunks = build_chunker(TARGET_LIMIT, TARGET_LIMIT).split_document(document)
    assert default_chunks == explicit_chunks


@pytest.mark.parametrize("target", [0, TARGET_LIMIT + 1])
def test_chunker_rejects_target_outside_limit(target: int) -> None:
    with pytest.raises(InvalidInputError):
        DocumentChunker(count_whitespace_tokens, TARGET_LIMIT, target)


def test_split_document_cuts_before_deeper_headings() -> None:
    text = "### 큰 제목\n본문 하나 둘\n#### 작은 제목\n본문 셋 넷 다섯"
    chunks = build_chunker(8).split_document(build_document(text))
    assert [chunk.title for chunk in chunks] == ["큰 제목", "작은 제목"]
    assert chunks[1].text.startswith("#### 작은 제목")


def test_split_document_cuts_before_top_level_heading_inside_body() -> None:
    text = "### 앞 제목\n본문 하나 둘\n# 문서 제목\n본문 셋 넷 다섯"
    chunks = build_chunker(8).split_document(build_document(text))
    assert chunks[1].text.startswith("# 문서 제목")
    assert chunks[1].title == "문서 제목"


def test_split_document_keeps_break_tags_and_nested_list_lines() -> None:
    text = "- 상위 항목<br>줄바꿈 뒤\n  - 하위 항목 하나\n    - 더 하위 항목 둘"
    chunks = build_chunker(5).split_document(build_document(text))
    assert len(chunks) > 1
    assert [line for chunk in chunks for line in chunk.text.split("\n")] == (
        text.split("\n")
    )


def test_split_document_cuts_long_cell_at_self_closing_break_tags() -> None:
    row = "| 항목 | 첫째 줄 내용<br/>둘째 줄 내용<br/>셋째 줄 내용<br/>넷째 줄 내용 |"
    chunks = build_chunker(ROW_LIMIT).split_document(build_document(row))
    assert len(chunks) > 1
    assert collect_words([chunk.text for chunk in chunks]) == (
        row.replace("<br/>", "<br/> ").split()
    )


def test_split_document_cuts_long_sentence_at_commas() -> None:
    text = "첫째 값, 둘째 값, 셋째 값, 넷째 값"
    chunks = build_chunker(4).split_document(build_document(text))
    assert [chunk.text for chunk in chunks] == ["첫째 값, 둘째 값,", "셋째 값, 넷째 값"]


def test_split_document_returns_one_chunk_for_heading_only_document() -> None:
    chunks = build_chunker(SMALL_LIMIT).split_document(build_document("### 제목만"))
    assert [(chunk.text, chunk.title) for chunk in chunks] == [("### 제목만", "제목만")]


def test_split_document_keeps_rows_of_table_without_separator_row_in_order() -> None:
    row_lines = [f"| 값{number} | 내용{number} |" for number in range(9)]
    chunks = build_chunker(TABLE_LIMIT).split_document(
        build_document("\n".join(row_lines))
    )
    assert len(chunks) > 1
    assert [line for chunk in chunks for line in chunk.text.split("\n")] == row_lines


def test_split_document_keeps_order_around_row_longer_than_limit() -> None:
    long_row = (
        "| " + ", ".join(f"값{number} 내용{number}" for number in range(30)) + " |"
    )
    row_lines = [*TABLE_HEADER_LINES, "| 앞 | 행 |", long_row, "| 뒤 | 행 |"]
    chunks = build_chunker(TABLE_LIMIT).split_document(
        build_document("\n".join(row_lines))
    )
    chunk_words = collect_words([chunk.text for chunk in chunks])
    assert chunk_words == " ".join(row_lines).split()
    assert all(count_whitespace_tokens(chunk.text) <= TABLE_LIMIT for chunk in chunks)


def test_split_document_keeps_a_lone_hash_line_at_the_start_as_body() -> None:
    chunks = build_chunker(HUGE_LIMIT).split_document(
        build_document("##\n본문 내용입니다")
    )
    assert [chunk.text for chunk in chunks] == ["##\n본문 내용입니다"]
    assert chunks[0].title is None


def test_split_document_keeps_a_middle_lone_hash_line_under_the_previous_title() -> (
    None
):
    text = "## 제목\n앞 본문\n##\n뒤 본문"
    chunks = build_chunker(HUGE_LIMIT).split_document(build_document(text))
    assert [chunk.text for chunk in chunks] == [text]
    assert chunks[0].title == "제목"


def test_split_document_continues_past_a_lone_hash_line_to_later_sections() -> None:
    text = "##\n첫 본문\n\n## 둘째 제목\n둘째 본문"
    chunks = build_chunker(4, 3).split_document(build_document(text))
    assert collect_content_lines([chunk.text for chunk in chunks]) == [
        "##",
        "첫 본문",
        "## 둘째 제목",
        "둘째 본문",
    ]
    assert chunks[-1].title == "둘째 제목"


def test_split_document_treats_a_hash_line_with_a_space_as_an_empty_heading() -> None:
    chunks = build_chunker(HUGE_LIMIT).split_document(
        build_document("## \n본문 내용입니다")
    )
    assert len(chunks) == 1
    assert chunks[0].title is None


LONG_ROW_LIMIT = 20
LONG_ROW_CELL_COUNT = 30
ESCAPED_PIPE = chr(92) + "|"
LONG_ROW_HEADER_LINES = ["| 가 | 나 |", "| --- | --- |"]
HEADER_CELL_LIMIT = 28
PAIR_CELL_LIMIT = 36
PERIOD_CELL_LIMIT = 8
PERIOD_HEADER_LIMIT = 22
PERIOD_CELL = "가 나 다 라 마 바 사 아. 자"


def build_row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def collect_cells(texts: list[str]) -> list[str]:
    return [
        cell.strip()
        for text in texts
        for line in text.split("\n")
        for cell in split_row_into_cells(line)
    ]


def test_split_document_cuts_long_single_row_at_cell_boundaries() -> None:
    cells = [f"셀{number}" for number in range(LONG_ROW_CELL_COUNT)]
    chunks = build_chunker(LONG_ROW_LIMIT).split_document(
        build_document(build_row(cells))
    )
    assert len(chunks) > 1
    assert all(
        count_whitespace_tokens(chunk.text) <= LONG_ROW_LIMIT for chunk in chunks
    )
    assert all(
        chunk.text.startswith("|") and chunk.text.endswith("|") for chunk in chunks
    )
    assert collect_cells([chunk.text for chunk in chunks]) == cells


def test_split_document_keeps_repeated_cells_of_long_row() -> None:
    cells = ["", "**수준 1**", "**수준 2**", "**수준 3**", ""] * 12
    chunks = build_chunker(LONG_ROW_LIMIT).split_document(
        build_document("|" + "|".join(f" {cell} " for cell in cells) + "|")
    )
    assert len(chunks) > 1
    assert all(
        count_whitespace_tokens(chunk.text) <= LONG_ROW_LIMIT for chunk in chunks
    )
    assert collect_cells([chunk.text for chunk in chunks]) == cells


def test_split_document_drops_header_when_cell_count_differs_from_row() -> None:
    cells = [f"셀{number}" for number in range(LONG_ROW_CELL_COUNT)]
    table_text = "\n".join([*LONG_ROW_HEADER_LINES, build_row(cells)])
    chunks = build_chunker(LONG_ROW_LIMIT).split_document(build_document(table_text))
    assert len(chunks) > 1
    for chunk in chunks:
        assert not any(line in chunk.text for line in LONG_ROW_HEADER_LINES)
        assert count_whitespace_tokens(chunk.text) <= LONG_ROW_LIMIT
    assert collect_cells([chunk.text for chunk in chunks]) == cells


def build_words(prefix: str, word_count: int) -> str:
    return " ".join(f"{prefix}{number}" for number in range(word_count))


def test_split_document_attaches_only_header_cell_of_each_cut_cell() -> None:
    cells = ["1분기 " + build_words("값", 11), "2002 " + build_words("억", 11)]
    cells.append("비고 " + build_words("참", 11))
    table_text = "\n".join(
        ["| 분기 | 매출액 | 비고 |", "| --- | --- | --- |", build_row(cells)]
    )
    chunks = build_chunker(HEADER_CELL_LIMIT).split_document(build_document(table_text))
    assert [chunk.text.split("\n") for chunk in chunks] == [
        ["| 분기 |", "| --- |", build_row(cells[:1])],
        ["| 매출액 |", "| --- |", build_row(cells[1:2])],
        ["| 비고 |", "| --- |", build_row(cells[2:])],
    ]


def test_split_document_drops_header_when_header_cell_count_differs() -> None:
    cells = [build_words(name, 9) for name in "가나다라"]
    table_text = "\n".join(["| A | B | C |", "| --- | --- | --- |", build_row(cells)])
    chunks = build_chunker(PAIR_CELL_LIMIT).split_document(build_document(table_text))
    assert chunks
    assert all("| A |" not in chunk.text for chunk in chunks)
    assert collect_cells([chunk.text for chunk in chunks]) == cells


def test_split_document_attaches_header_cells_of_consecutive_cells_in_order() -> None:
    cells = [build_words(name, 9) for name in "가나다라"]
    table_text = "\n".join(
        [
            "| A | B | C | D |",
            "| --- | --- | --- | --- |",
            build_row(cells),
        ]
    )
    chunks = build_chunker(PAIR_CELL_LIMIT).split_document(build_document(table_text))
    assert [chunk.text.split("\n") for chunk in chunks] == [
        ["| A | B |", "| --- | --- |", build_row(cells[:2])],
        ["| C | D |", "| --- | --- |", build_row(cells[2:])],
    ]


def test_split_document_cuts_oversized_cell_of_long_row_at_sentences() -> None:
    sentence_cell = "첫째 문장 입니다. 둘째 문장 입니다. 셋째 문장 입니다."
    cells = ["앞", sentence_cell, "뒤"]
    chunks = build_chunker(SENTENCE_LIMIT).split_document(
        build_document(build_row(cells))
    )
    assert all(
        count_whitespace_tokens(chunk.text) <= SENTENCE_LIMIT for chunk in chunks
    )
    assert collect_words([chunk.text for chunk in chunks]) == (build_row(cells).split())


def test_split_document_raises_ingest_error_when_one_cell_cannot_be_cut() -> None:
    cells = ["앞", "끊을 곳 없는 아주 긴 칸 내용"]
    with pytest.raises(IngestError, match="한 문장"):
        build_chunker(SENTENCE_LIMIT).split_document(build_document(build_row(cells)))


def test_split_document_keeps_row_within_limit_whole() -> None:
    row = build_row(["가", "나", "다"])
    chunks = build_chunker(LONG_ROW_LIMIT).split_document(build_document(row))
    assert [chunk.text for chunk in chunks] == [row]


def test_split_document_keeps_sentence_cut_of_long_row_under_header_table() -> None:
    table_text = "\n".join([*LONG_ROW_HEADER_LINES, BREAK_TAG_ROW])
    chunks = build_chunker(ROW_LIMIT).split_document(build_document(table_text))
    assert collect_words([chunk.text for chunk in chunks]) == (
        table_text.replace("<br>", "<br> ").split()
    )


def test_split_row_into_cells_keeps_escaped_pipe_inside_cell() -> None:
    row = f"| 가{ESCAPED_PIPE}나 | 다 |  |"
    assert split_row_into_cells(row) == [f" 가{ESCAPED_PIPE}나 ", " 다 ", "  "]


def test_split_row_into_cells_rejects_row_ending_with_escaped_pipe() -> None:
    assert split_row_into_cells(f"| 가 | 나{ESCAPED_PIPE}") == []


def test_split_document_does_not_cut_long_row_at_escaped_pipe() -> None:
    cells = [
        f"셀{number}{ESCAPED_PIPE}값{number}" for number in range(LONG_ROW_CELL_COUNT)
    ]
    chunks = build_chunker(LONG_ROW_LIMIT).split_document(
        build_document(build_row(cells))
    )
    assert len(chunks) > 1
    assert collect_cells([chunk.text for chunk in chunks]) == cells


def assert_period_row_cut_within_limit(text: str) -> list[str]:
    chunks = build_chunker(PERIOD_CELL_LIMIT).split_document(build_document(text))
    assert chunks
    assert all(
        count_whitespace_tokens(chunk.text) <= PERIOD_CELL_LIMIT for chunk in chunks
    )
    chunk_words = collect_words([chunk.text for chunk in chunks])
    assert [word for word in chunk_words if word != "|"] == [
        word for word in text.split() if word != "|"
    ]
    return [chunk.text for chunk in chunks]


def test_split_document_cuts_single_row_with_period_in_cell_at_cells() -> None:
    texts = assert_period_row_cut_within_limit(build_row(["앞", PERIOD_CELL, "뒤"]))
    assert len(texts) > 1


def test_split_document_cuts_headerless_table_row_with_period_in_cell() -> None:
    table_text = "\n".join([build_row(["앞", "뒤"]), build_row(["앞", PERIOD_CELL])])
    texts = assert_period_row_cut_within_limit(table_text)
    assert len(texts) > 1


def test_split_document_cuts_table_row_after_paragraph_with_period_in_cell() -> None:
    text = "\n\n".join(["앞 설명 문장입니다", build_row(["앞", PERIOD_CELL, "뒤"])])
    assert_period_row_cut_within_limit(text)


def test_split_document_cuts_header_table_row_with_period_in_cell_by_header_cell() -> (
    None
):
    long_cell = build_words("가", 21) + ". " + build_words("나", 5)
    table_text = "\n".join(
        ["| 분기 | 비고 |", "| --- | --- |", build_row(["1분기", long_cell])]
    )
    chunks = build_chunker(PERIOD_HEADER_LIMIT).split_document(
        build_document(table_text)
    )
    assert chunks[0].text.split("\n") == ["| 분기 |", "| --- |", "| 1분기 |"]
    assert all(
        count_whitespace_tokens(chunk.text) <= PERIOD_HEADER_LIMIT for chunk in chunks
    )
