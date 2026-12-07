from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from kant4.finetune.evaluate.dev_input import require_record_id
from kant4.finetune.evaluate.eval_conditions import (
    build_generation_conditions,
    confirm_generation_conditions,
)
from kant4.finetune.evaluate.eval_preparation import EvalInputs
from kant4.finetune.evaluate.eval_storage import (
    append_jsonl_record,
    index_records_by_id,
    read_jsonl_records,
    truncate_partial_last_line,
)
from kant4.finetune.evaluate.experiment_loader import EvalTarget
from kant4.finetune.train.answer_generation import (
    GenerationResult,
    generate_answer,
    load_adapter_for_inference,
)
from kant4.finetune.train.jsonl_source import QaRecord
from kant4.finetune.train.manifests import format_utc_timestamp
from kant4.finetune.train.model_setup import release_gpu_memory

GENERATED_AT_KEY = "generated_at"


@dataclass(frozen=True)
class GenerationRunReport:
    run_dir: str
    already_generated: int
    newly_generated: int
    skipped_by_budget: int
    truncated_partial_line: bool


def list_pending_records(
    target: EvalTarget, records: Sequence[QaRecord]
) -> list[QaRecord]:
    generated_ids = index_records_by_id(
        read_jsonl_records(target.eval_paths.generations_path)
    ).keys()
    return [
        record for record in records if require_record_id(record) not in generated_ids
    ]


def generate_pending_answers(
    target: EvalTarget, pending_records: Sequence[QaRecord]
) -> list[GenerationResult]:
    inference_model = load_adapter_for_inference(
        target.generation_settings, target.final_adapter_dir
    )
    generations: list[GenerationResult] = []
    for record in pending_records:
        generation = generate_answer(
            inference_model.model,
            inference_model.tokenizer,
            record,
            target.generation_settings,
        )
        append_jsonl_record(
            target.eval_paths.generations_path,
            {
                **generation,
                GENERATED_AT_KEY: format_utc_timestamp(datetime.now(UTC)),
            },
        )
        generations.append(generation)
    return generations


def generate_target_answers(
    target: EvalTarget, records: Sequence[QaRecord]
) -> GenerationRunReport:
    truncated = truncate_partial_last_line(target.eval_paths.generations_path)
    pending_records = list_pending_records(target, records)
    generations: list[GenerationResult] = []
    if pending_records:
        generations = generate_pending_answers(target, pending_records)
        release_gpu_memory()
    return GenerationRunReport(
        run_dir=str(target.run_dir),
        already_generated=len(records) - len(pending_records),
        newly_generated=len(pending_records),
        skipped_by_budget=sum(
            generation["skip_reason"] is not None for generation in generations
        ),
        truncated_partial_line=truncated,
    )


def confirm_all_generation_conditions(inputs: EvalInputs) -> None:
    for target in inputs.targets:
        confirm_generation_conditions(
            target.eval_paths,
            build_generation_conditions(
                target, inputs.dev_dataset, inputs.settings.field_mapping
            ),
        )


def run_dev_generation(inputs: EvalInputs) -> list[GenerationRunReport]:
    confirm_all_generation_conditions(inputs)
    reports: list[GenerationRunReport] = []
    for target in inputs.targets:
        release_gpu_memory()
        reports.append(generate_target_answers(target, inputs.records))
    return reports
