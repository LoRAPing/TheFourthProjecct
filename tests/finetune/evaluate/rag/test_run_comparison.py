from pathlib import Path

import pytest

from kant4.finetune.evaluate.rag.errors import RunComparisonMismatchError
from kant4.finetune.evaluate.rag.evaluation_types import (
    EvaluationSplit,
    MetricName,
    RunComparison,
    RunLabel,
)
from kant4.finetune.evaluate.rag.run_comparison import (
    COMPARISON_FILE_NAME,
    COMPARISON_SUMMARY_FILE_NAME,
    compare_runs,
    render_comparison_markdown,
    write_comparison_files,
)
from tests.finetune.evaluate.rag.run_builders import build_run

FAITHFULNESS = MetricName.FAITHFULNESS
QUALITY = MetricName.QUALITY


def test_compare_runs_averages_only_items_scored_in_both_runs() -> None:
    base = build_run(
        RunLabel.BASE,
        {
            "1": {FAITHFULNESS: 0.5, QUALITY: 3.0},
            "2": {FAITHFULNESS: None, QUALITY: 3.0},
            "3": {FAITHFULNESS: 1.0, QUALITY: 3.0},
        },
    )
    tuned = build_run(
        RunLabel.TUNED,
        {
            "1": {FAITHFULNESS: 1.0, QUALITY: 4.0},
            "2": {FAITHFULNESS: 1.0, QUALITY: 5.0},
            "3": {FAITHFULNESS: 1.0, QUALITY: 5.0},
        },
    )

    comparison = compare_runs(base, tuned)

    faithfulness = comparison.metrics[FAITHFULNESS]
    assert faithfulness.paired_count == 2
    assert faithfulness.base_mean == 0.75
    assert faithfulness.tuned_mean == 1.0
    assert faithfulness.delta == 0.25
    quality = comparison.metrics[QUALITY]
    assert quality.paired_count == 3
    assert quality.delta == pytest.approx(5 / 3)
    assert comparison.item_count == 3
    assert comparison.tuned_meta.adapter_commit_sha == "abc123"


def test_compare_runs_has_no_means_when_nothing_is_paired() -> None:
    base = build_run(RunLabel.BASE, {"1": {FAITHFULNESS: None, QUALITY: 1.0}})
    tuned = build_run(RunLabel.TUNED, {"1": {FAITHFULNESS: 1.0, QUALITY: 1.0}})

    comparison = compare_runs(base, tuned)

    assert comparison.metrics[FAITHFULNESS].paired_count == 0
    assert comparison.metrics[FAITHFULNESS].delta is None


def test_compare_runs_rejects_different_item_ids() -> None:
    base = build_run(RunLabel.BASE, {"1": {FAITHFULNESS: 1.0, QUALITY: 1.0}})
    tuned = build_run(RunLabel.TUNED, {"2": {FAITHFULNESS: 1.0, QUALITY: 1.0}})

    with pytest.raises(RunComparisonMismatchError, match="문항 id"):
        compare_runs(base, tuned)


def test_compare_runs_rejects_different_splits() -> None:
    values = {"1": {FAITHFULNESS: 1.0, QUALITY: 1.0}}
    base = build_run(RunLabel.BASE, values)
    tuned = build_run(RunLabel.TUNED, values, split=EvaluationSplit.TEST)

    with pytest.raises(RunComparisonMismatchError, match="분할"):
        compare_runs(base, tuned)


def test_compare_runs_rejects_different_retrieval_settings() -> None:
    values = {"1": {FAITHFULNESS: 1.0, QUALITY: 1.0}}
    base = build_run(RunLabel.BASE, values)
    tuned = build_run(RunLabel.TUNED, values)
    tuned = tuned.model_copy(
        update={"meta": tuned.meta.model_copy(update={"retrieval_count": 10})}
    )

    with pytest.raises(RunComparisonMismatchError, match="검색 개수"):
        compare_runs(base, tuned)


def test_compare_runs_rejects_swapped_labels() -> None:
    values = {"1": {FAITHFULNESS: 1.0, QUALITY: 1.0}}

    with pytest.raises(RunComparisonMismatchError, match="base"):
        compare_runs(
            build_run(RunLabel.TUNED, values), build_run(RunLabel.TUNED, values)
        )
    with pytest.raises(RunComparisonMismatchError, match="tuned"):
        compare_runs(build_run(RunLabel.BASE, values), build_run(RunLabel.BASE, values))


def test_write_comparison_files_writes_json_and_markdown(tmp_path: Path) -> None:
    values = {"1": {FAITHFULNESS: 0.5, QUALITY: 2.0}}
    comparison = compare_runs(
        build_run(RunLabel.BASE, values),
        build_run(RunLabel.TUNED, {"1": {FAITHFULNESS: 1.0, QUALITY: 4.0}}),
    )

    directory = write_comparison_files(comparison, tmp_path, "compare-dev")

    stored = RunComparison.model_validate_json(
        (directory / COMPARISON_FILE_NAME).read_text(encoding="utf-8")
    )
    assert stored == comparison
    markdown = (directory / COMPARISON_SUMMARY_FILE_NAME).read_text(encoding="utf-8")
    assert markdown == render_comparison_markdown(comparison)
    assert "| faithfulness | 1 | 0.500 | 1.000 | +0.500 |" in markdown
    assert "adapter=abc123" in markdown
