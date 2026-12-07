from pathlib import Path

import pytest

from kant4.finetune.evaluate.rag.errors import RunFileReadError
from kant4.finetune.evaluate.rag.evaluation_types import (
    MetricName,
    MetricScore,
    RunLabel,
    ScoreState,
)
from kant4.finetune.evaluate.rag.run_report import (
    RESULTS_FILE_NAME,
    SUMMARY_FILE_NAME,
    read_run_file,
    render_run_summary_markdown,
    summarize_metric_scores,
    write_run_files,
)
from tests.finetune.evaluate.rag.builders import build_scored
from tests.finetune.evaluate.rag.run_builders import build_run

NOT_APPLICABLE = MetricScore(state=ScoreState.NOT_APPLICABLE, reason="해당 없음")
UNAVAILABLE = MetricScore(state=ScoreState.UNAVAILABLE, reason="실패")


def test_summarize_metric_scores_counts_states_and_averages_only_scored() -> None:
    summary = summarize_metric_scores(
        [build_scored(1.0), build_scored(0.0), NOT_APPLICABLE, UNAVAILABLE, UNAVAILABLE]
    )

    assert summary.scored == 2
    assert summary.not_applicable == 1
    assert summary.unavailable == 2
    assert summary.mean == 0.5


def test_summarize_metric_scores_has_no_mean_without_scored_values() -> None:
    summary = summarize_metric_scores([UNAVAILABLE, NOT_APPLICABLE])

    assert summary.mean is None
    assert summary.scored == 0


def test_build_run_summarizes_each_metric_over_items() -> None:
    run = build_run(
        RunLabel.BASE,
        {
            "1": {MetricName.FAITHFULNESS: 1.0, MetricName.QUALITY: 4.0},
            "2": {MetricName.FAITHFULNESS: None, MetricName.QUALITY: 2.0},
        },
    )

    assert run.summary[MetricName.FAITHFULNESS].scored == 1
    assert run.summary[MetricName.FAITHFULNESS].unavailable == 1
    assert run.summary[MetricName.QUALITY].mean == 3.0


def test_write_run_files_writes_json_and_summary_that_read_back_equal(
    tmp_path: Path,
) -> None:
    run = build_run(
        RunLabel.TUNED,
        {"1": {MetricName.FAITHFULNESS: 0.5, MetricName.QUALITY: 5.0}},
    )

    run_directory = write_run_files(run, tmp_path / "evaluate")

    assert run_directory == tmp_path / "evaluate" / run.meta.run_name
    assert read_run_file(run_directory / RESULTS_FILE_NAME) == run
    summary_text = (run_directory / SUMMARY_FILE_NAME).read_text(encoding="utf-8")
    assert "tuned" in summary_text
    assert "abc123" in summary_text
    assert "| faithfulness | 0.500 | 1 | 0 | 0 |" in summary_text


def test_render_run_summary_markdown_lists_model_meta_and_metric_rows() -> None:
    run = build_run(
        RunLabel.BASE,
        {"1": {MetricName.FAITHFULNESS: None, MetricName.QUALITY: 3.0}},
    )

    text = render_run_summary_markdown(run)

    assert "생성 모델: base-model" in text
    assert "평가 모델: gpt-6-luna" in text
    assert "| faithfulness | - | 0 | 0 | 1 |" in text
    assert "| q | 3.000 | 1 | 0 | 0 |" in text


def test_read_run_file_reports_unreadable_file(tmp_path: Path) -> None:
    broken_file = tmp_path / "results.json"
    broken_file.write_text("{not json", encoding="utf-8")

    with pytest.raises(RunFileReadError):
        read_run_file(broken_file)
    with pytest.raises(RunFileReadError):
        read_run_file(tmp_path / "missing.json")
