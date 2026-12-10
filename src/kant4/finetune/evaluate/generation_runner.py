from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from transformers import AutoTokenizer, PreTrainedTokenizerBase

from kant4.finetune.evaluate.dev_input import require_record_id
from kant4.finetune.evaluate.eval_conditions import (
    build_generation_conditions,
    confirm_generation_conditions,
)
from kant4.finetune.evaluate.eval_length import (
    apply_eval_length_to_target,
    build_eval_length_record,
)
from kant4.finetune.evaluate.eval_preparation import EvalInputs
from kant4.finetune.evaluate.eval_storage import (
    append_jsonl_record,
    index_records_by_id,
    read_jsonl_records,
    truncate_partial_last_line,
)
from kant4.finetune.evaluate.experiment_loader import EvalQuantization, EvalTarget
from kant4.finetune.train.answer_generation import (
    GenerationResult,
    InferenceModel,
    generate_answer,
    load_adapter_for_inference,
    load_base_for_inference,
)
from kant4.finetune.train.jsonl_source import QaRecord
from kant4.finetune.train.manifests import format_utc_timestamp
from kant4.finetune.train.model_setup import (
    load_approved_tokenizer,
    release_gpu_memory,
)
from kant4.finetune.train.qlora_4bit import use_nf4_loading_path
from kant4.finetune.train.settings import SftRunSettings

GENERATED_AT_KEY = "generated_at"


@dataclass(frozen=True)
class GenerationRunReport:
    run_dir: str
    eval_max_total_tokens: int
    already_generated: int
    newly_generated: int
    skipped_by_budget: int
    truncated_partial_line: bool


def load_adapter_with_training_quantization(
    settings: SftRunSettings, adapter_dir: Path, quantization: EvalQuantization
) -> InferenceModel:
    match quantization:
        case "int8":
            return load_adapter_for_inference(settings, adapter_dir)
        case "nf4":
            with use_nf4_loading_path():
                return load_adapter_for_inference(settings, adapter_dir)


def load_base_with_quantization(
    settings: SftRunSettings, quantization: EvalQuantization
) -> InferenceModel:
    match quantization:
        case "int8":
            return load_base_for_inference(settings)
        case "nf4":
            with use_nf4_loading_path():
                return load_base_for_inference(settings)


def load_target_inference_model(target: EvalTarget) -> InferenceModel:
    quantization = target.generation_config["quantization"]
    if target.final_adapter_dir is None:
        return load_base_with_quantization(target.generation_settings, quantization)
    return load_adapter_with_training_quantization(
        target.generation_settings, target.final_adapter_dir, quantization
    )


def load_adapter_tokenizer(adapter_dir: Path) -> PreTrainedTokenizerBase:
    adapter_tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
        str(adapter_dir)
    )
    return adapter_tokenizer


def load_target_tokenizer(target: EvalTarget) -> PreTrainedTokenizerBase:
    if target.final_adapter_dir is None:
        return load_approved_tokenizer(target.generation_settings)
    return load_adapter_tokenizer(target.final_adapter_dir)


def measure_eval_length_for_target(
    target: EvalTarget, dev_records: Sequence[QaRecord]
) -> EvalTarget:
    eval_length = build_eval_length_record(
        load_target_tokenizer(target),
        dev_records,
        target.generation_config,
    )
    return apply_eval_length_to_target(target, eval_length)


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
    inference_model = load_target_inference_model(target)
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
        eval_max_total_tokens=target.generation_settings.max_total_tokens,
        already_generated=len(records) - len(pending_records),
        newly_generated=len(pending_records),
        skipped_by_budget=sum(
            generation["skip_reason"] is not None for generation in generations
        ),
        truncated_partial_line=truncated,
    )


def confirm_all_generation_conditions(
    inputs: EvalInputs, measured_targets: Sequence[EvalTarget]
) -> None:
    for target in measured_targets:
        confirm_generation_conditions(
            target.eval_paths,
            build_generation_conditions(
                target, inputs.dev_dataset, inputs.settings.field_mapping
            ),
        )


def run_dev_generation(inputs: EvalInputs) -> list[GenerationRunReport]:
    measured_targets = [
        measure_eval_length_for_target(target, inputs.dev_dataset.records)
        for target in inputs.targets
    ]
    confirm_all_generation_conditions(inputs, measured_targets)
    reports: list[GenerationRunReport] = []
    for target in measured_targets:
        release_gpu_memory()
        reports.append(generate_target_answers(target, inputs.records))
    return reports
