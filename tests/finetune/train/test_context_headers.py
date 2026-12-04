import dataclasses

import pytest

from kant4.finetune.train.chat_tokenization import build_chat_messages
from kant4.finetune.train.context_headers import (
    ContextHeaderOrigin,
    build_context_items,
    build_index_header_chunk,
    build_training_chunk,
    count_context_header_origins,
    derive_heading_title,
    describe_context_header_origin,
    describe_index_header_origin,
    find_file_name_problem,
    find_index_header_chunk,
    has_row_title,
    is_control_character,
    resolve_chunk_source,
    resolve_chunk_title,
)
from kant4.finetune.train.jsonl_source import QaRecord
from kant4.finetune.train.row_exclusions import ExcludedReason
from kant4.finetune.train.source_statuses import SourceCheck
from kant4.rag.indexing import DocumentChunker, DocumentFileReader
from kant4.rag.prompting import AnswerPromptTemplate, extract_source_ids
from kant4.shared_model.types import Chunk, ContextItem
from tests.finetune.train.conftest import build_index_chunk
from tests.rag.builders import FIXTURE_DOCUMENTS_DIR

HEADING_CONTEXT = "### 1. 소각할 주식의 종류와 수\n- **보통주식 (주)**: 120,000"
PLAIN_CONTEXT = "당사는 컨테이너 운송을 영위한다.\n\n### 가. 매출\n매출은 10억원이다."
SPECIAL_DOC_TYPE = "전환가액_신주인수권행사가액_교환가액의조정(안내공시)"
WHOLE_DOCUMENT_CHUNK_TOKENS = 100_000
BASE_RECORD = QaRecord(
    context=HEADING_CONTEXT,
    question="소각할 보통주식 수는?",
    reference_answer="120,000주입니다.",
    record_id="q-1",
    doc_id="90001",
    company="가나전자",
    doc_type="주식소각결정",
)
INDEX_HEADER_CHUNK = build_index_chunk(
    "가나전자_주식소각결정(정정).md", 7, "색인 본문", "가. 소각 개요", (8, 9)
)
INDEX_CHECKED_RECORD = dataclasses.replace(
    BASE_RECORD,
    source_check=SourceCheck(
        status="index_chunk_id",
        source=INDEX_HEADER_CHUNK.source,
        index_chunk=INDEX_HEADER_CHUNK,
    ),
)


def count_whitespace_tokens(text: str) -> int:
    return len(text.split())


def require_training_chunk(record: QaRecord) -> Chunk:
    training_chunk = build_training_chunk(record)
    assert not isinstance(training_chunk, ExcludedReason)
    return training_chunk


def render_training_user_prompt(record: QaRecord) -> str:
    return build_chat_messages(record, None)[-1].content


def render_serving_user_prompt(question: str, chunk: Chunk) -> str:
    serving_input = AnswerPromptTemplate().build_model_input(
        question, [ContextItem(source_id="S1", chunk=chunk)]
    )
    return serving_input.messages[-1].content


def find_s1_header_line(user_prompt: str) -> str:
    return next(line for line in user_prompt.splitlines() if line.startswith("[S1] "))


def read_first_fixture_chunks() -> list[Chunk]:
    chunker = DocumentChunker(count_whitespace_tokens, WHOLE_DOCUMENT_CHUNK_TOKENS)
    documents = DocumentFileReader().read_documents(FIXTURE_DOCUMENTS_DIR).documents
    return [chunker.split_document(document)[0] for document in documents]


@pytest.mark.parametrize(
    ("name", "expected_problem"),
    [
        (SPECIAL_DOC_TYPE, None),
        ("SK하이닉스", None),
        ("", "빈 값"),
        (" 가나전자", "앞뒤 공백"),
        ("가나전자\n", "앞뒤 공백"),
        ("정정/사업보고서", "경로 구분자"),
        ("정정\\사업보고서", "경로 구분자"),
        ("주식<소각>", "금지 문자"),
        ("가나:전자", "금지 문자"),
        ('가나"전자', "금지 문자"),
        ("가나?전자", "금지 문자"),
        ("가나\t전자", "제어 문자"),
        ("가나\x7f전자", "제어 문자"),
    ],
)
def test_find_file_name_problem_allows_brackets_and_names_forbidden_parts(
    name: str, expected_problem: str | None
) -> None:
    problem = find_file_name_problem(name)

    if expected_problem is None:
        assert problem is None
    else:
        assert problem is not None
        assert expected_problem in problem


def test_is_control_character_flags_c0_and_delete_only() -> None:
    assert [is_control_character(character) for character in "\x00\x1f\x7f a가"] == [
        True,
        True,
        True,
        False,
        False,
        False,
    ]


def test_resolve_chunk_source_builds_index_file_name_from_company_and_doc_type() -> (
    None
):
    special_record = dataclasses.replace(
        BASE_RECORD, company="SK하이닉스", doc_type=SPECIAL_DOC_TYPE
    )

    assert resolve_chunk_source(BASE_RECORD) == "가나전자_주식소각결정.md"
    assert resolve_chunk_source(special_record) == (f"SK하이닉스_{SPECIAL_DOC_TYPE}.md")


def test_resolve_chunk_source_prefers_row_source_over_company_and_doc_type() -> None:
    record = dataclasses.replace(
        BASE_RECORD, source="다라해운_사업보고서.md", company=None, doc_type=None
    )

    assert resolve_chunk_source(record) == "다라해운_사업보고서.md"


@pytest.mark.parametrize(
    ("record", "expected_detail"),
    [
        (
            dataclasses.replace(BASE_RECORD, source="../다라해운_사업보고서.md"),
            "source 에 경로 구분자",
        ),
        (dataclasses.replace(BASE_RECORD, source="다라해운_사업보고서.txt"), "확장자"),
        (dataclasses.replace(BASE_RECORD, source=".md"), "확장자"),
        (
            dataclasses.replace(BASE_RECORD, source=" 다라해운_사업보고서.md"),
            "앞뒤 공백",
        ),
        (dataclasses.replace(BASE_RECORD, company=None), "company 에 빈 값"),
        (dataclasses.replace(BASE_RECORD, company=""), "company 에 빈 값"),
        (dataclasses.replace(BASE_RECORD, doc_type=None), "doc_type 에 빈 값"),
        (
            dataclasses.replace(BASE_RECORD, doc_type="정정/사업보고서"),
            "doc_type 에 경로 구분자",
        ),
        (
            dataclasses.replace(BASE_RECORD, doc_type="주식소각결정 "),
            "doc_type 에 앞뒤 공백",
        ),
        (
            dataclasses.replace(BASE_RECORD, company="가나*전자"),
            "company 에 파일 이름 금지 문자",
        ),
        (
            dataclasses.replace(BASE_RECORD, doc_type="주식\x00소각"),
            "doc_type 에 제어 문자",
        ),
    ],
)
def test_resolve_chunk_source_excludes_names_the_index_could_not_have(
    record: QaRecord, expected_detail: str
) -> None:
    excluded = resolve_chunk_source(record)

    assert isinstance(excluded, ExcludedReason)
    assert excluded.code == "unconfirmed_source"
    assert expected_detail in excluded.detail


def test_resolve_chunk_title_uses_row_title_then_chunker_heading_rule() -> None:
    titled_record = dataclasses.replace(BASE_RECORD, title="소각 개요")
    blank_titled_record = dataclasses.replace(BASE_RECORD, title="  ")
    plain_record = dataclasses.replace(BASE_RECORD, context=PLAIN_CONTEXT)

    assert resolve_chunk_title(titled_record, "a.md") == "소각 개요"
    assert has_row_title(blank_titled_record) is False
    assert resolve_chunk_title(blank_titled_record, "a.md") == (
        "1. 소각할 주식의 종류와 수"
    )
    assert resolve_chunk_title(plain_record, "a.md") is None


def test_derive_heading_title_skips_leading_blank_lines_like_the_chunker() -> None:
    assert derive_heading_title("a.md", f"\n  \n{HEADING_CONTEXT}") == (
        "1. 소각할 주식의 종류와 수"
    )
    assert derive_heading_title("a.md", PLAIN_CONTEXT) is None


def test_build_training_chunk_follows_index_identifiers_and_row_pages() -> None:
    record = dataclasses.replace(BASE_RECORD, pages=(3, 4))

    training_chunk = require_training_chunk(record)

    assert (training_chunk.source, training_chunk.doc_id) == (
        "가나전자_주식소각결정.md",
        "가나전자_주식소각결정",
    )
    assert training_chunk.chunk_id == "q-1"
    assert training_chunk.title == "1. 소각할 주식의 종류와 수"
    assert training_chunk.pages == (3, 4)
    assert training_chunk.text == HEADING_CONTEXT


def test_build_context_items_numbers_the_only_chunk_s1() -> None:
    context_items = build_context_items(BASE_RECORD)

    assert not isinstance(context_items, ExcludedReason)
    assert [context_item.source_id for context_item in context_items] == ["S1"]
    assert isinstance(
        build_context_items(dataclasses.replace(BASE_RECORD, company=None)),
        ExcludedReason,
    )


def test_training_and_serving_render_same_s1_header_for_indexed_fixture_chunks() -> (
    None
):
    for indexed_chunk in read_first_fixture_chunks():
        company, _, doc_type = indexed_chunk.doc_id.partition("_")
        record = dataclasses.replace(
            BASE_RECORD, context=indexed_chunk.text, company=company, doc_type=doc_type
        )

        training_prompt = render_training_user_prompt(record)
        serving_prompt = render_serving_user_prompt(record.question, indexed_chunk)

        assert training_prompt == serving_prompt
        assert find_s1_header_line(training_prompt) == (
            find_s1_header_line(serving_prompt)
        )
        assert extract_source_ids(training_prompt) == ["S1"]


@pytest.mark.parametrize(
    ("record", "expected_header_line"),
    [
        (
            dataclasses.replace(
                BASE_RECORD,
                source="다라해운_사업보고서.md",
                title="가. 매출 현황",
                pages=(3, 4),
            ),
            "[S1] 다라해운_사업보고서.md 가. 매출 현황 p.3-4",
        ),
        (
            dataclasses.replace(
                BASE_RECORD, company="SK하이닉스", doc_type=SPECIAL_DOC_TYPE
            ),
            f"[S1] SK하이닉스_{SPECIAL_DOC_TYPE}.md 1. 소각할 주식의 종류와 수",
        ),
        (
            dataclasses.replace(BASE_RECORD, context=PLAIN_CONTEXT),
            "[S1] 가나전자_주식소각결정.md",
        ),
    ],
)
def test_training_and_serving_render_same_s1_header_for_each_file_name_rule(
    record: QaRecord, expected_header_line: str
) -> None:
    training_chunk = require_training_chunk(record)
    indexed_chunk = Chunk(
        chunk_id=f"{training_chunk.doc_id}#0",
        doc_id=training_chunk.doc_id,
        source=training_chunk.source,
        title=training_chunk.title,
        pages=training_chunk.pages,
        text=record.context,
    )

    training_prompt = render_training_user_prompt(record)
    serving_prompt = render_serving_user_prompt(record.question, indexed_chunk)

    assert find_s1_header_line(training_prompt) == expected_header_line
    assert find_s1_header_line(serving_prompt) == expected_header_line
    assert extract_source_ids(training_prompt) == extract_source_ids(serving_prompt)


def test_build_training_chunk_takes_header_and_ids_from_index_chunk() -> None:
    training_chunk = require_training_chunk(INDEX_CHECKED_RECORD)

    assert find_index_header_chunk(BASE_RECORD) is None
    assert find_index_header_chunk(INDEX_CHECKED_RECORD) == INDEX_HEADER_CHUNK
    assert training_chunk == build_index_header_chunk(
        INDEX_CHECKED_RECORD, INDEX_HEADER_CHUNK
    )
    assert (training_chunk.chunk_id, training_chunk.doc_id) == (
        "가나전자_주식소각결정(정정)#7",
        "가나전자_주식소각결정(정정)",
    )
    assert (training_chunk.source, training_chunk.title, training_chunk.pages) == (
        "가나전자_주식소각결정(정정).md",
        "가. 소각 개요",
        (8, 9),
    )
    assert training_chunk.text == HEADING_CONTEXT
    assert find_s1_header_line(render_training_user_prompt(INDEX_CHECKED_RECORD)) == (
        "[S1] 가나전자_주식소각결정(정정).md 가. 소각 개요 p.8-9"
    )


def test_build_training_chunk_keeps_row_rules_without_matched_index_chunk() -> None:
    unconfirmed_record = dataclasses.replace(
        BASE_RECORD,
        source_check=SourceCheck(
            status="derived_unconfirmed", source="가나전자_주식소각결정.md"
        ),
    )

    assert require_training_chunk(unconfirmed_record) == require_training_chunk(
        BASE_RECORD
    )


def test_describe_index_header_origin_marks_missing_index_title_and_pages() -> None:
    untitled_chunk = build_index_chunk("a.md", 0, "본문")

    assert describe_index_header_origin(INDEX_HEADER_CHUNK) == ContextHeaderOrigin(
        source="index_chunk", title="index_chunk", pages="index_chunk"
    )
    assert describe_index_header_origin(untitled_chunk) == ContextHeaderOrigin(
        source="index_chunk", title="none", pages="none"
    )


def test_describe_context_header_origin_reports_where_each_part_came_from() -> None:
    assert describe_context_header_origin(BASE_RECORD) == ContextHeaderOrigin(
        source="company_doc_type", title="heading", pages="none"
    )
    assert describe_context_header_origin(
        dataclasses.replace(
            BASE_RECORD, source="a.md", title="제목", pages=(1,), context=PLAIN_CONTEXT
        )
    ) == ContextHeaderOrigin(source="row", title="row", pages="row")
    assert describe_context_header_origin(INDEX_CHECKED_RECORD) == (
        ContextHeaderOrigin(
            source="index_chunk", title="index_chunk", pages="index_chunk"
        )
    )
    with pytest.raises(ValueError, match="헤더를 만들 수 없는 행"):
        describe_context_header_origin(dataclasses.replace(BASE_RECORD, company=None))


def test_count_context_header_origins_counts_each_part() -> None:
    records = [
        BASE_RECORD,
        dataclasses.replace(BASE_RECORD, context=PLAIN_CONTEXT),
        dataclasses.replace(BASE_RECORD, source="a.md", title="제목", pages=(2,)),
        INDEX_CHECKED_RECORD,
    ]

    assert count_context_header_origins(records) == {
        "source_from_row": 1,
        "source_from_company_doc_type": 2,
        "source_from_index_chunk": 1,
        "title_from_row": 1,
        "title_from_heading": 1,
        "title_from_index_chunk": 1,
        "title_missing": 1,
        "pages_from_row": 1,
        "pages_from_index_chunk": 1,
        "pages_missing": 2,
    }
