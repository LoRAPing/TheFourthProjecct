from kant4.finetune.evaluate.output_checks import (
    extract_answer_field_or_raw_text,
    read_generated_answer_fields,
    select_judged_model_answer,
    summarize_machine_checks,
)
from tests.finetune.evaluate.run_dir_builders import build_generation_line


def test_read_generated_answer_fields_reads_status_and_answer() -> None:
    fields = read_generated_answer_fields(
        '```json\n{"status": "answered", "answer": "답", "source_ids": ["S1"]}\n```'
    )
    assert (fields.status, fields.answer) == ("answered", "답")


def test_extract_answer_field_or_raw_text_falls_back_to_raw_text() -> None:
    assert extract_answer_field_or_raw_text("평문 답변") == "평문 답변"
    assert extract_answer_field_or_raw_text('{"answer": "답"}') == "답"


def test_select_judged_model_answer_skips_rows_without_answer() -> None:
    skipped_line = build_generation_line("q1", skip_reason="예산 부족")
    assert select_judged_model_answer(skipped_line) is None
    plain_line = build_generation_line("q2", answer_text="평문")
    assert select_judged_model_answer(plain_line) == "평문"


def test_summarize_machine_checks_counts_json_status_stop_and_skips() -> None:
    lines = [
        build_generation_line("q1"),
        build_generation_line("q2", answer_text="평문"),
        build_generation_line("q3", stopped_by_end_token=False),
        build_generation_line("q4", skip_reason="예산 부족"),
    ]
    summary = summarize_machine_checks(lines)
    assert summary["total_rows"] == 4
    assert summary["skipped_rows"] == 1
    assert summary["generated_rows"] == 3
    assert summary["rag_json_valid_rows"] == 2
    assert summary["rag_json_invalid_rows"] == 1
    assert summary["status_counts"] == {"answered": 2, "unparsed": 1}
    assert summary["stopped_by_end_token_rows"] == 2
    assert summary["not_stopped_rows"] == 1
    assert summary["mean_generated_tokens"] == 20
    assert summary["max_generated_tokens"] == 20


def test_summarize_machine_checks_handles_no_generated_rows() -> None:
    summary = summarize_machine_checks([])
    assert summary["mean_generated_tokens"] is None
    assert summary["max_generated_tokens"] is None
