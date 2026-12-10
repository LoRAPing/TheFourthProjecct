from pathlib import Path

import pytest

from kant4.finetune.evaluate.eval_storage import (
    EvalStorageError,
    append_jsonl_record,
    build_eval_paths,
    index_records_by_id,
    read_jsonl_records,
    truncate_partial_last_line,
)


def test_build_eval_paths_places_all_files_under_eval_dir(tmp_path: Path) -> None:
    eval_paths = build_eval_paths(tmp_path, "evaluation/dev")
    file_paths = [
        eval_paths.generations_path,
        eval_paths.judgements_path,
        eval_paths.summary_json_path,
        eval_paths.summary_markdown_path,
        eval_paths.eval_manifest_path,
        eval_paths.eval_conditions_path,
    ]
    assert eval_paths.eval_dir == tmp_path / "evaluation" / "dev"
    assert all(path.parent == eval_paths.eval_dir for path in file_paths)
    assert not any(
        path.is_relative_to(tmp_path / "final_adapter") for path in file_paths
    )


@pytest.mark.parametrize("eval_dirname", ["final_adapter", "final_adapter/dev", "../x"])
def test_build_eval_paths_rejects_final_adapter_or_outside_run_dir(
    tmp_path: Path, eval_dirname: str
) -> None:
    with pytest.raises(EvalStorageError):
        build_eval_paths(tmp_path / "run", eval_dirname)


def test_append_jsonl_record_appends_lines_in_order(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "eval" / "lines.jsonl"
    append_jsonl_record(jsonl_path, {"record_id": "q1", "text": "가"})
    append_jsonl_record(jsonl_path, {"record_id": "q2", "text": "나"})
    assert read_jsonl_records(jsonl_path) == [
        {"record_id": "q1", "text": "가"},
        {"record_id": "q2", "text": "나"},
    ]


def test_read_jsonl_records_returns_empty_list_for_missing_file(
    tmp_path: Path,
) -> None:
    assert read_jsonl_records(tmp_path / "missing.jsonl") == []


def test_read_jsonl_records_rejects_broken_middle_line(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "lines.jsonl"
    jsonl_path.write_text('{"record_id": "q1"}\n{broken\n', encoding="utf-8")
    with pytest.raises(EvalStorageError, match="2번째 줄"):
        read_jsonl_records(jsonl_path)


def test_truncate_partial_last_line_removes_unfinished_tail(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "lines.jsonl"
    jsonl_path.write_text('{"record_id": "q1"}\n{"record_id": "q', encoding="utf-8")
    assert truncate_partial_last_line(jsonl_path) is True
    assert jsonl_path.read_text(encoding="utf-8") == '{"record_id": "q1"}\n'
    assert truncate_partial_last_line(jsonl_path) is False


def test_truncate_partial_last_line_ignores_missing_file(tmp_path: Path) -> None:
    assert truncate_partial_last_line(tmp_path / "missing.jsonl") is False


def test_index_records_by_id_rejects_line_without_record_id() -> None:
    with pytest.raises(EvalStorageError, match="record_id"):
        index_records_by_id([{"text": "x"}])
