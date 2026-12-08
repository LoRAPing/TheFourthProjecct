from pathlib import Path

from kant4.finetune.evaluate.rag.errors import (
    EvaluationDatasetError,
    FinalTestSplitGuardError,
)
from kant4.finetune.evaluate.rag.evaluation_types import EvaluationItem, EvaluationSplit
from kant4.finetune.train.conversation_turns import read_clarification_reply
from kant4.finetune.train.jsonl_source import (
    QaRecord,
    SourceRow,
    build_qa_record,
    read_jsonl_rows,
)

FINAL_TEST_FILE_STEM = "test"
MAX_REPORTED_ROW_PROBLEMS = 5


def check_split_matches_file(path: Path, split: EvaluationSplit) -> None:
    is_final_test_file = path.stem == FINAL_TEST_FILE_STEM
    if is_final_test_file and split is not EvaluationSplit.TEST:
        raise FinalTestSplitGuardError(
            f"{path.name} 은 최종평가 파일이다. "
            "한 번만 읽도록 --final-test 가 있을 때만 연다."
        )
    if split is EvaluationSplit.TEST and not is_final_test_file:
        raise FinalTestSplitGuardError(
            f"--final-test 인데 {path.name} 은 {FINAL_TEST_FILE_STEM}.jsonl 이 아니다."
        )


def build_qa_record_from_row(row: SourceRow) -> QaRecord:
    if row.record is None:
        raise ValueError(row.error or "parse_error")
    qa_record = build_qa_record(row.record)
    if qa_record.record_id is None:
        raise ValueError("id 가 없다")
    return qa_record


def build_evaluation_item(qa_record: QaRecord) -> EvaluationItem:
    return EvaluationItem(
        item_id=qa_record.record_id or "",
        company=qa_record.company,
        doc_type=qa_record.doc_type,
        question=qa_record.question,
        reference_answer=qa_record.reference_answer,
        clarification_reply=read_clarification_reply(qa_record.clarification),
    )


def build_evaluation_item_from_row(row: SourceRow) -> EvaluationItem:
    return build_evaluation_item(build_qa_record_from_row(row))


def parse_rows(rows: list[SourceRow]) -> tuple[list[EvaluationItem], list[str]]:
    items: list[EvaluationItem] = []
    problems: list[str] = []
    for row in rows:
        try:
            items.append(build_evaluation_item_from_row(row))
        except ValueError as error:
            problems.append(f"{row.row_number}행: {error}")
    return items, problems


def find_duplicate_item_ids(items: list[EvaluationItem]) -> list[str]:
    seen_ids: set[str] = set()
    duplicate_ids: list[str] = []
    for item in items:
        if item.item_id in seen_ids:
            duplicate_ids.append(item.item_id)
        seen_ids.add(item.item_id)
    return duplicate_ids


def load_evaluation_items(path: Path, split: EvaluationSplit) -> list[EvaluationItem]:
    check_split_matches_file(path, split)
    try:
        rows = read_jsonl_rows(path, {})
    except OSError as error:
        raise EvaluationDatasetError(
            f"평가 파일을 읽지 못했다: {path.name} ({type(error).__name__})"
        ) from error
    items, problems = parse_rows(rows)
    if problems:
        shown_problems = "; ".join(problems[:MAX_REPORTED_ROW_PROBLEMS])
        raise EvaluationDatasetError(
            f"평가 파일 {path.name} 에 잘못된 행이 {len(problems)}개 있다: "
            f"{shown_problems}"
        )
    duplicate_ids = find_duplicate_item_ids(items)
    if duplicate_ids:
        raise EvaluationDatasetError(f"id 가 겹친다: {', '.join(duplicate_ids[:5])}")
    if not items:
        raise EvaluationDatasetError(f"평가 파일 {path.name} 에 행이 없다")
    return items
