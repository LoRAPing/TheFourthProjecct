import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from kant4.finetune.evaluate.eval_conditions import (
    EvalConditionsMismatchError,
    GenerationConditions,
    build_archived_judgements_name,
    build_generation_conditions,
    build_judging_conditions,
    confirm_generation_conditions,
    confirm_judging_conditions,
    describe_condition_differences,
    read_recorded_conditions,
)
from kant4.finetune.evaluate.eval_storage import append_jsonl_record
from kant4.finetune.evaluate.experiment_loader import EvalTarget
from kant4.finetune.evaluate.judge_prompt_text import JUDGE_PROMPT_VERSION
from tests.finetune.evaluate.builders import SAMPLE_METRICS_DOCUMENT
from tests.finetune.evaluate.run_dir_builders import (
    build_eval_inputs,
    build_eval_target,
    build_generation_line,
    build_judge_settings,
)

OTHER_METRICS_DOCUMENT = "# 지표 문서\n\n바뀐 기준"


def build_sample_generation_conditions(
    target: EvalTarget,
    dev_file_sha256: str = "2" * 64,
    field_mapping: dict[str, str] | None = None,
) -> GenerationConditions:
    inputs = build_eval_inputs([target], [], dev_file_sha256=dev_file_sha256)
    return build_generation_conditions(target, inputs.dev_dataset, field_mapping or {})


def test_build_generation_conditions_collects_dev_adapter_and_config(
    tmp_path: Path,
) -> None:
    target = build_eval_target(tmp_path / "run")
    conditions = build_sample_generation_conditions(target, field_mapping={"q": "a"})
    assert conditions["dev_file_sha256"] == "2" * 64
    assert conditions["field_mapping"] == {"q": "a"}
    assert conditions["final_adapter_file_sha256"] == target.final_adapter_file_sha256
    assert conditions["generation_config"] == target.generation_config


def test_build_judging_conditions_collects_judge_settings_and_document_hash() -> None:
    conditions = build_judging_conditions(
        build_judge_settings("judge-a", max_new_tokens=128), SAMPLE_METRICS_DOCUMENT
    )
    assert conditions == {
        "judge_model_name": "judge-a",
        "judge_transport": "openai",
        "judge_prompt_version": JUDGE_PROMPT_VERSION,
        "metrics_document_sha256": hashlib.sha256(
            SAMPLE_METRICS_DOCUMENT.encode("utf-8")
        ).hexdigest(),
        "judge_max_new_tokens": 128,
        "judge_temperature": None,
    }


def test_describe_condition_differences_lists_nested_keys_with_both_values() -> None:
    differences = describe_condition_differences(
        {"dev": "a", "config": {"tokens": 1, "same": True}},
        {"dev": "b", "config": {"tokens": 2, "same": True}, "added": None},
    )
    assert differences == [
        "added: 기록 없음 / 지금 None",
        "config.tokens: 기록 1 / 지금 2",
        "dev: 기록 'a' / 지금 'b'",
    ]


def test_build_archived_judgements_name_uses_utc_timestamp() -> None:
    moment = datetime(2026, 12, 8, 1, 2, 3, tzinfo=UTC)
    assert build_archived_judgements_name(moment) == (
        "judgements.archived-20261208T010203Z.jsonl"
    )


def test_confirm_generation_conditions_writes_record_for_new_folder(
    tmp_path: Path,
) -> None:
    target = build_eval_target(tmp_path / "run")
    conditions = build_sample_generation_conditions(target)
    confirm_generation_conditions(target.eval_paths, conditions)
    recorded = read_recorded_conditions(target.eval_paths.eval_conditions_path)
    assert recorded == {
        "generation": json.loads(json.dumps(conditions)),
        "judging": None,
    }


def test_confirm_generation_conditions_accepts_same_conditions_again(
    tmp_path: Path,
) -> None:
    target = build_eval_target(tmp_path / "run")
    conditions = build_sample_generation_conditions(target)
    confirm_generation_conditions(target.eval_paths, conditions)
    append_jsonl_record(target.eval_paths.generations_path, build_generation_line("q1"))
    confirm_generation_conditions(target.eval_paths, conditions)


def test_confirm_generation_conditions_stops_on_field_mapping_change(
    tmp_path: Path,
) -> None:
    target = build_eval_target(tmp_path / "run")
    confirm_generation_conditions(
        target.eval_paths, build_sample_generation_conditions(target)
    )
    append_jsonl_record(target.eval_paths.generations_path, build_generation_line("q1"))
    with pytest.raises(EvalConditionsMismatchError, match=r"field_mapping\.q"):
        confirm_generation_conditions(
            target.eval_paths,
            build_sample_generation_conditions(target, field_mapping={"q": "a"}),
        )


def test_confirm_generation_conditions_replaces_record_when_no_results_remain(
    tmp_path: Path,
) -> None:
    target = build_eval_target(tmp_path / "run")
    confirm_generation_conditions(
        target.eval_paths, build_sample_generation_conditions(target)
    )
    changed = build_sample_generation_conditions(target, field_mapping={"q": "a"})
    confirm_generation_conditions(target.eval_paths, changed)
    recorded = read_recorded_conditions(target.eval_paths.eval_conditions_path)
    assert recorded == {"generation": json.loads(json.dumps(changed)), "judging": None}


def test_confirm_generation_conditions_stops_for_results_without_record(
    tmp_path: Path,
) -> None:
    target = build_eval_target(tmp_path / "run")
    append_jsonl_record(target.eval_paths.generations_path, build_generation_line("q1"))
    with pytest.raises(EvalConditionsMismatchError, match="이전 버전"):
        confirm_generation_conditions(
            target.eval_paths, build_sample_generation_conditions(target)
        )
    assert not target.eval_paths.eval_conditions_path.exists()


def test_confirm_judging_conditions_keeps_generation_and_adds_judging(
    tmp_path: Path,
) -> None:
    target = build_eval_target(tmp_path / "run")
    generation = build_sample_generation_conditions(target)
    judging = build_judging_conditions(build_judge_settings(), SAMPLE_METRICS_DOCUMENT)
    confirm_generation_conditions(target.eval_paths, generation)
    conditions = confirm_judging_conditions(target.eval_paths, generation, judging)
    recorded = read_recorded_conditions(target.eval_paths.eval_conditions_path)
    assert conditions == {"generation": generation, "judging": judging}
    assert recorded == json.loads(json.dumps(conditions))


def test_confirm_judging_conditions_replaces_judging_when_no_judgements_remain(
    tmp_path: Path,
) -> None:
    target = build_eval_target(tmp_path / "run")
    generation = build_sample_generation_conditions(target)
    first_judging = build_judging_conditions(
        build_judge_settings(), SAMPLE_METRICS_DOCUMENT
    )
    second_judging = build_judging_conditions(
        build_judge_settings(), OTHER_METRICS_DOCUMENT
    )
    confirm_judging_conditions(target.eval_paths, generation, first_judging)
    conditions = confirm_judging_conditions(
        target.eval_paths, generation, second_judging
    )
    assert conditions["judging"] == second_judging


def test_confirm_judging_conditions_stops_when_judgements_exist_without_record(
    tmp_path: Path,
) -> None:
    target = build_eval_target(tmp_path / "run")
    generation = build_sample_generation_conditions(target)
    confirm_generation_conditions(target.eval_paths, generation)
    target.eval_paths.judgements_path.write_text('{"record_id": "q1"}\n', "utf-8")
    with pytest.raises(EvalConditionsMismatchError, match="채점 조건 기록 없음"):
        confirm_judging_conditions(
            target.eval_paths,
            generation,
            build_judging_conditions(build_judge_settings(), SAMPLE_METRICS_DOCUMENT),
        )


def test_read_recorded_conditions_rejects_record_without_generation(
    tmp_path: Path,
) -> None:
    conditions_path = tmp_path / "eval_conditions.json"
    conditions_path.write_text('{"judging": null}', encoding="utf-8")
    with pytest.raises(EvalConditionsMismatchError, match="생성 조건"):
        read_recorded_conditions(conditions_path)
