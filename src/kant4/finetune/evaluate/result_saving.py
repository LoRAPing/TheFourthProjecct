from collections.abc import Sequence
from dataclasses import dataclass

from kant4.finetune.evaluate.dev_input import require_record_id
from kant4.finetune.evaluate.eval_conditions import (
    EvalConditions,
    build_generation_conditions,
    build_judging_conditions,
    confirm_judging_conditions,
)
from kant4.finetune.evaluate.eval_manifest import EvalProvenance, build_eval_manifest
from kant4.finetune.evaluate.eval_preparation import EvalInputs
from kant4.finetune.evaluate.eval_storage import read_jsonl_records
from kant4.finetune.evaluate.experiment_loader import EvalTarget
from kant4.finetune.evaluate.output_checks import (
    MachineCheckSummary,
    summarize_machine_checks,
)
from kant4.finetune.evaluate.summary import (
    EvalSummary,
    build_eval_summary,
    keep_selected_lines,
    render_summary_markdown,
)
from kant4.finetune.train.jsonl_source import QaRecord
from kant4.finetune.train.manifests import write_json_atomically


@dataclass(frozen=True)
class SavedEvaluation:
    summary: EvalSummary
    saved_files: list[str]


def summarize_target_machine_checks(
    target: EvalTarget, selected_ids: set[str]
) -> MachineCheckSummary:
    return summarize_machine_checks(
        keep_selected_lines(
            read_jsonl_records(target.eval_paths.generations_path), selected_ids
        ),
        target.generation_config["training_max_total_tokens"],
        target.generation_config["include_over_limit_samples"],
    )


def summarize_target_files(
    target: EvalTarget, records: Sequence[QaRecord]
) -> EvalSummary:
    selected_ids = {require_record_id(record) for record in records}
    return build_eval_summary(
        run_dir=str(target.run_dir),
        experiment_id=target.experiment_id,
        selected_ids=selected_ids,
        machine_checks=summarize_target_machine_checks(target, selected_ids),
        judgement_lines=read_jsonl_records(target.eval_paths.judgements_path),
    )


def confirm_saved_conditions(
    target: EvalTarget, provenance: EvalProvenance
) -> EvalConditions:
    return confirm_judging_conditions(
        target.eval_paths,
        build_generation_conditions(
            target, provenance.dev_dataset, provenance.field_mapping
        ),
        build_judging_conditions(
            provenance.judge_settings, provenance.metrics_document
        ),
    )


def save_target_evaluation(
    target: EvalTarget,
    records: Sequence[QaRecord],
    provenance: EvalProvenance,
    conditions: EvalConditions,
) -> SavedEvaluation:
    eval_paths = target.eval_paths
    summary = summarize_target_files(target, records)
    write_json_atomically(eval_paths.summary_json_path, summary)
    eval_paths.summary_markdown_path.write_text(
        render_summary_markdown(summary), encoding="utf-8"
    )
    write_json_atomically(
        eval_paths.eval_manifest_path,
        build_eval_manifest(target, provenance, conditions),
    )
    return SavedEvaluation(
        summary=summary,
        saved_files=[
            str(eval_paths.summary_json_path),
            str(eval_paths.summary_markdown_path),
            str(eval_paths.eval_manifest_path),
        ],
    )


def save_evaluation_results(
    inputs: EvalInputs, provenance: EvalProvenance
) -> list[SavedEvaluation]:
    confirmed_conditions = [
        confirm_saved_conditions(target, provenance) for target in inputs.targets
    ]
    return [
        save_target_evaluation(target, inputs.records, provenance, conditions)
        for target, conditions in zip(inputs.targets, confirmed_conditions, strict=True)
    ]


def summarize_machine_checks_by_run(
    inputs: EvalInputs,
) -> dict[str, MachineCheckSummary]:
    selected_ids = {require_record_id(record) for record in inputs.records}
    return {
        str(target.run_dir): summarize_target_machine_checks(target, selected_ids)
        for target in inputs.targets
    }
