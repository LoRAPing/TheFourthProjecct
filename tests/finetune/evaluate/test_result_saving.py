import json
from pathlib import Path

from pydantic import SecretStr

from kant4.finetune.evaluate.eval_manifest import build_eval_provenance
from kant4.finetune.evaluate.eval_settings import build_judge_run_settings
from kant4.finetune.evaluate.eval_storage import append_jsonl_record
from kant4.finetune.evaluate.result_saving import (
    save_evaluation_results,
    summarize_machine_checks_by_run,
)
from kant4.shared_model.types import ModelRef, ModelRole
from tests.finetune.evaluate.builders import SAMPLE_METRICS_DOCUMENT
from tests.finetune.evaluate.run_dir_builders import (
    FINAL_ADAPTER_FILES,
    build_eval_inputs,
    build_eval_target,
    build_generation_line,
    build_qa_record,
)


def test_save_evaluation_results_writes_files_outside_final_adapter(
    tmp_path: Path,
) -> None:
    target = build_eval_target(tmp_path / "run")
    append_jsonl_record(target.eval_paths.generations_path, build_generation_line("q1"))
    inputs = build_eval_inputs([target], [build_qa_record("q1")])
    provenance = build_eval_provenance(
        inputs,
        ModelRef(role=ModelRole.JUDGE, model_name="judge-model"),
        build_judge_run_settings(inputs.settings, SecretStr("sample")),
        SAMPLE_METRICS_DOCUMENT,
        tmp_path,
    )
    saved = save_evaluation_results(inputs, provenance)
    saved_paths = [Path(file_path) for file_path in saved[0].saved_files]
    final_adapter_dir = target.run_dir / "final_adapter"
    assert all(path.is_file() for path in saved_paths)
    assert all(path.parent == target.eval_paths.eval_dir for path in saved_paths)
    assert not any(path.is_relative_to(final_adapter_dir) for path in saved_paths)
    assert sorted(path.name for path in final_adapter_dir.iterdir()) == sorted(
        FINAL_ADAPTER_FILES
    )
    summary = json.loads(target.eval_paths.summary_json_path.read_text("utf-8"))
    assert summary["judging"]["not_judged_rows"] == 1
    assert saved[0].summary["machine_checks"]["generated_rows"] == 1


def test_summarize_machine_checks_by_run_reads_generation_file(
    tmp_path: Path,
) -> None:
    target = build_eval_target(tmp_path / "run")
    append_jsonl_record(target.eval_paths.generations_path, build_generation_line("q1"))
    append_jsonl_record(target.eval_paths.generations_path, build_generation_line("q2"))
    inputs = build_eval_inputs([target], [build_qa_record("q1")])
    machine_checks = summarize_machine_checks_by_run(inputs)
    assert machine_checks[str(target.run_dir)]["total_rows"] == 1
