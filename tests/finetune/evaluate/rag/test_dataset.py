import json
from pathlib import Path

import pytest

from kant4.finetune.evaluate.rag.dataset import load_evaluation_items
from kant4.finetune.evaluate.rag.errors import (
    EvaluationDatasetError,
    FinalTestSplitGuardError,
)
from kant4.finetune.evaluate.rag.evaluation_types import EvaluationSplit
from kant4.rag.prompting.instructions import COMPANY_NAME_CLARIFICATION_MESSAGE

CLARIFICATION = {
    "assistant": COMPANY_NAME_CLARIFICATION_MESSAGE,
    "user_reply": "가나전자입니다.",
}


def build_row(row_id: int, clarification: object = None) -> dict[str, object]:
    return {
        "id": row_id,
        "company": "가나전자",
        "doc_type": "주식소각결정",
        "question": f"질문 {row_id}",
        "context": "지문",
        "answer": f"정답 {row_id}",
        "clarification": clarification,
    }


def write_rows(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


def test_load_evaluation_items_reads_dev_rows_with_and_without_clarification(
    tmp_path: Path,
) -> None:
    dataset = write_rows(
        tmp_path / "dev.jsonl", [build_row(1), build_row(2, CLARIFICATION)]
    )

    items = load_evaluation_items(dataset, EvaluationSplit.DEV)

    assert [item.item_id for item in items] == ["1", "2"]
    assert items[0].reference_answer == "정답 1"
    assert items[0].clarification_reply is None
    assert items[1].clarification_reply == "가나전자입니다."
    assert items[1].company == "가나전자"


def test_load_evaluation_items_refuses_test_file_without_final_test_split(
    tmp_path: Path,
) -> None:
    dataset = write_rows(tmp_path / "test.jsonl", [build_row(1)])

    with pytest.raises(FinalTestSplitGuardError):
        load_evaluation_items(dataset, EvaluationSplit.DEV)


def test_load_evaluation_items_reads_test_file_when_final_test_split_is_given(
    tmp_path: Path,
) -> None:
    dataset = write_rows(tmp_path / "test.jsonl", [build_row(1)])

    items = load_evaluation_items(dataset, EvaluationSplit.TEST)

    assert [item.item_id for item in items] == ["1"]


def test_load_evaluation_items_refuses_final_test_split_for_other_file(
    tmp_path: Path,
) -> None:
    dataset = write_rows(tmp_path / "dev.jsonl", [build_row(1)])

    with pytest.raises(FinalTestSplitGuardError):
        load_evaluation_items(dataset, EvaluationSplit.TEST)


def test_load_evaluation_items_does_not_open_test_file_when_guard_fails(
    tmp_path: Path,
) -> None:
    missing_test_file = tmp_path / "test.jsonl"

    with pytest.raises(FinalTestSplitGuardError):
        load_evaluation_items(missing_test_file, EvaluationSplit.DEV)


def test_load_evaluation_items_reports_bad_rows_with_row_numbers(
    tmp_path: Path,
) -> None:
    broken_row = build_row(2)
    del broken_row["question"]
    dataset = write_rows(tmp_path / "dev.jsonl", [build_row(1), broken_row])

    with pytest.raises(EvaluationDatasetError, match="2행"):
        load_evaluation_items(dataset, EvaluationSplit.DEV)


def test_load_evaluation_items_rejects_clarification_with_other_assistant_text(
    tmp_path: Path,
) -> None:
    wrong_clarification = {"assistant": "다른 문구", "user_reply": "가나전자입니다."}
    dataset = write_rows(tmp_path / "dev.jsonl", [build_row(1, wrong_clarification)])

    with pytest.raises(EvaluationDatasetError, match="1행"):
        load_evaluation_items(dataset, EvaluationSplit.DEV)


def test_load_evaluation_items_rejects_duplicate_ids(tmp_path: Path) -> None:
    dataset = write_rows(tmp_path / "dev.jsonl", [build_row(1), build_row(1)])

    with pytest.raises(EvaluationDatasetError, match="겹친다"):
        load_evaluation_items(dataset, EvaluationSplit.DEV)


def test_load_evaluation_items_rejects_empty_file(tmp_path: Path) -> None:
    dataset = tmp_path / "dev.jsonl"
    dataset.write_text("", encoding="utf-8")

    with pytest.raises(EvaluationDatasetError, match="행이 없다"):
        load_evaluation_items(dataset, EvaluationSplit.DEV)


def test_load_evaluation_items_reports_missing_file(tmp_path: Path) -> None:
    with pytest.raises(EvaluationDatasetError, match="읽지 못했다"):
        load_evaluation_items(tmp_path / "dev.jsonl", EvaluationSplit.DEV)
