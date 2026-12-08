from datetime import timedelta
from pathlib import Path

import pytest

from kant4.finetune.evaluate.rag.errors import EvaluationSetupError
from kant4.finetune.evaluate.rag.evaluation_types import (
    EvaluationSplit,
    MetricName,
    RunLabel,
)
from kant4.finetune.evaluate.rag.run_setup import (
    RunIdentity,
    build_default_run_name,
    build_run_meta,
    check_session_store_ready,
    find_generation_role,
)
from kant4.shared_model.types import ModelRole
from kant4.util import EvaluationSettings, load_settings
from tests.finetune.evaluate.rag.builders import CLARIFICATION_REPLY, build_item
from tests.finetune.evaluate.rag.run_builders import CREATED_AT

TUNED_ENVIRONMENT = {
    "GENERATION_TUNED_MODEL_NAME": "sample-tuned",
    "GENERATION_TUNED_BASE_MODEL_ID": "sample/base-14b",
    "GENERATION_TUNED_ADAPTER_COMMIT_SHA": "0123abcd",
    "RETRIEVAL_K": "7",
}


def test_build_default_run_name_joins_label_split_date_and_time() -> None:
    name = build_default_run_name(RunLabel.TUNED, EvaluationSplit.TEST, CREATED_AT)

    assert name == "tuned-test-20261207-093000"


def test_build_default_run_name_differs_for_runs_on_the_same_day() -> None:
    later = CREATED_AT + timedelta(seconds=1)

    first = build_default_run_name(RunLabel.BASE, EvaluationSplit.DEV, CREATED_AT)
    second = build_default_run_name(RunLabel.BASE, EvaluationSplit.DEV, later)

    assert first != second
    assert second == "base-dev-20261207-093001"


def test_find_generation_role_maps_labels_to_model_roles() -> None:
    assert find_generation_role(RunLabel.BASE) is ModelRole.BASE
    assert find_generation_role(RunLabel.TUNED) is ModelRole.TUNED


def test_check_session_store_ready_rejects_clarification_items_without_session() -> (
    None
):
    items = [build_item("1"), build_item("2", clarification_reply=CLARIFICATION_REPLY)]

    with pytest.raises(EvaluationSetupError, match="SESSION_STORE"):
        check_session_store_ready(load_settings({}), items)


def test_check_session_store_ready_accepts_items_without_clarification() -> None:
    check_session_store_ready(load_settings({}), [build_item("1")])


def test_check_session_store_ready_accepts_postgres_session_store() -> None:
    settings = load_settings(
        {
            "SESSION_STORE": "postgres",
            "DATABASE_URL": "postgresql://user:sample-credential@db:5432/kant4",
        }
    )

    check_session_store_ready(
        settings, [build_item("1", clarification_reply=CLARIFICATION_REPLY)]
    )


def test_build_run_meta_records_tuned_model_and_run_settings() -> None:
    identity = RunIdentity(
        run_name="tuned-dev-20261207-093000",
        run_label=RunLabel.TUNED,
        split=EvaluationSplit.DEV,
        dataset_path=Path("elsewhere") / "dev.jsonl",
        created_at=CREATED_AT,
    )

    meta = build_run_meta(
        identity,
        3,
        load_settings(TUNED_ENVIRONMENT),
        EvaluationSettings(),
        [MetricName.ANSWER_RELEVANCY],
    )

    assert meta.generation_model_name == "sample-tuned"
    assert meta.base_model_id == "sample/base-14b"
    assert meta.adapter_commit_sha == "0123abcd"
    assert meta.retrieval_count == 7
    assert meta.dataset_file_name == "dev.jsonl"
    assert meta.item_count == 3
    assert meta.evaluation_model_name == "gpt-6-luna"
    assert meta.ragas_extra_metrics == ["answer_relevancy"]
    assert meta.created_at == CREATED_AT
