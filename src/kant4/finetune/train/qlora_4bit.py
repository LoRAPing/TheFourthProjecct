from collections.abc import Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import cast

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from . import answer_generation, model_setup, optimizer_comparison, smoke_pipeline
from .answer_generation import GenerationResult
from .hub_publishing import configure_hub_timeout
from .jsonl_source import JsonValue
from .manifests import update_run_manifest
from .model_setup import (
    ConfiguredModule,
    LoadedBaseModel,
    QuantizationReport,
    TrainingSession,
    describe_quantization,
    read_weight_identity,
    reject_unsupported_sequence_length,
)
from .oom_search import is_out_of_memory_error
from .optimizer_comparison import OptimizerComparison, run_optimizer_comparison
from .session_check import SessionReport, read_peak_vram
from .settings import ActualConfig, SftRunSettings, TrainProfile, build_actual_config
from .smoke_pipeline import (
    RESUME_PEAK_VRAM_BASIS_WITH_LOAD,
    PreparedData,
    ProfileAttemptResult,
    ResumeResult,
    RunPaths,
    build_profile_run_label,
    build_run_paths,
    convert_passed_to_check_status,
    record_pipeline_check,
    resume_run,
    run_profile_attempt,
)
from .smoke_publishing import (
    HubReloadResult,
    HubSkipped,
    verify_hub_reload,
    verify_local_reload,
)

QUANTIZATION_TYPE_4BIT = "nf4"
TRAINING_METHOD_4BIT = "4bit QLoRA SFT"
RUN_LABEL_PREFIX_4BIT = "nf4"
LINEAR_4BIT_CLASS_NAME = "Linear4bit"
COMPUTE_DTYPE_4BIT_NAME = "bfloat16"
TORCH_DTYPE_PREFIX = "torch."
BASE_WEIGHTS_4BIT_CHECK_NAME = "base_weights_4bit_frozen"
RESUME_MODEL_LOAD_FAILURE_STAGE = "resume_model_load"


class Nf4QuantizationReport(QuantizationReport):
    quant_type: str | None
    compute_dtype: str | None
    double_quant: bool
    linear_4bit_module_count: int
    nf4_weight_module_count: int


def read_quantization_values(model: ConfiguredModule) -> Mapping[str, object]:
    quantization_config = getattr(model.config, "quantization_config", None)
    if quantization_config is None:
        return {}
    if isinstance(quantization_config, Mapping):
        return cast(Mapping[str, object], quantization_config)
    config_values: dict[str, object] = quantization_config.to_dict()
    return config_values


def normalize_dtype_name(dtype_value: object) -> str | None:
    if dtype_value is None:
        return None
    return str(dtype_value).removeprefix(TORCH_DTYPE_PREFIX)


def has_nf4_weight(module: torch.nn.Module) -> bool:
    quant_state = getattr(getattr(module, "weight", None), "quant_state", None)
    return getattr(quant_state, "quant_type", None) == QUANTIZATION_TYPE_4BIT


def describe_nf4_quantization(model: ConfiguredModule) -> Nf4QuantizationReport:
    config_values = read_quantization_values(model)
    linear_4bit_modules = [
        module
        for module in model.modules()
        if type(module).__name__ == LINEAR_4BIT_CLASS_NAME
    ]
    quant_type = config_values.get("bnb_4bit_quant_type")
    return Nf4QuantizationReport(
        **describe_quantization(model),
        quant_type=quant_type if isinstance(quant_type, str) else None,
        compute_dtype=normalize_dtype_name(config_values.get("bnb_4bit_compute_dtype")),
        double_quant=config_values.get("bnb_4bit_use_double_quant") is True,
        linear_4bit_module_count=len(linear_4bit_modules),
        nf4_weight_module_count=sum(
            1 for module in linear_4bit_modules if has_nf4_weight(module)
        ),
    )


def is_nf4_bf16_report(report: Nf4QuantizationReport) -> bool:
    return (
        report["load_in_4bit"]
        and not report["load_in_8bit"]
        and report["quant_type"] == QUANTIZATION_TYPE_4BIT
        and report["compute_dtype"] == COMPUTE_DTYPE_4BIT_NAME
        and report["linear_4bit_module_count"] > 0
        and report["nf4_weight_module_count"] == report["linear_4bit_module_count"]
    )


def load_nf4_base_model(
    settings: SftRunSettings, max_seq_length: int
) -> LoadedBaseModel:
    from unsloth import FastLanguageModel

    configure_hub_timeout(settings.hub_timeout_seconds)
    reject_unsupported_sequence_length(settings, max_seq_length)
    loaded_model: PreTrainedModel
    loader_tokenizer: PreTrainedTokenizerBase
    loaded_model, loader_tokenizer = FastLanguageModel.from_pretrained(
        model_name=settings.model_id,
        revision=settings.model_revision,
        max_seq_length=max_seq_length,
        dtype=torch.bfloat16,
        load_in_4bit=True,
        load_in_8bit=False,
        use_exact_model_name=settings.use_exact_model_name,
        use_gradient_checkpointing=settings.gradient_checkpointing,
    )
    quantization_report = describe_nf4_quantization(loaded_model)
    if not is_nf4_bf16_report(quantization_report):
        raise ValueError(
            f"{settings.model_id} 를 4bit NF4·BF16 연산으로 불러오지 못했다: "
            f"{quantization_report}. load_in_4bit·quant_type='nf4'·"
            "compute_dtype='bfloat16'·Linear4bit 층 수를 확인하고, 2번 셀의 "
            "unsloth·bitsandbytes 버전과 settings.model_id 가 이미 양자화된 "
            "저장소가 아닌지 본다."
        )
    return LoadedBaseModel(
        model=loaded_model,
        loader_tokenizer=loader_tokenizer,
        weight_identity=read_weight_identity(loaded_model),
        quantization_report=quantization_report,
    )


def build_nf4_actual_config(
    settings: SftRunSettings, profile: TrainProfile, training_max_length: int
) -> ActualConfig:
    actual_config = build_actual_config(settings, profile, training_max_length)
    actual_config["quantization"] = QUANTIZATION_TYPE_4BIT
    return actual_config


def build_nf4_profile_run_label(profile: TrainProfile) -> str:
    return f"{RUN_LABEL_PREFIX_4BIT}-{build_profile_run_label(profile)}"


def record_nf4_loaded_model(run_paths: RunPaths, session: TrainingSession) -> None:
    quantization_report = session.quantization_report
    update_run_manifest(
        run_paths.run_manifest_path,
        {
            "weight_repo_id": session.weight_identity.repo_id,
            "weight_revision": session.weight_identity.revision,
            "quantization": cast(JsonValue, quantization_report),
        },
    )
    record_pipeline_check(
        run_paths.run_manifest_path,
        BASE_WEIGHTS_4BIT_CHECK_NAME,
        convert_passed_to_check_status(
            quantization_report["load_in_4bit"]
            and not quantization_report["load_in_8bit"]
            and session.trainable_report["only_lora_trainable"]
        ),
        cast(JsonValue, {**quantization_report, **session.trainable_report}),
    )


NF4_LOADING_REPLACEMENTS: tuple[tuple[ModuleType, str, object], ...] = (
    (model_setup, "load_quantized_base_model", load_nf4_base_model),
    (answer_generation, "load_quantized_base_model", load_nf4_base_model),
    (smoke_pipeline, "build_actual_config", build_nf4_actual_config),
    (smoke_pipeline, "TRAINING_METHOD", TRAINING_METHOD_4BIT),
    (smoke_pipeline, "record_loaded_model", record_nf4_loaded_model),
    (smoke_pipeline, "build_profile_run_label", build_nf4_profile_run_label),
    (optimizer_comparison, "build_actual_config", build_nf4_actual_config),
    (optimizer_comparison, "record_loaded_model", record_nf4_loaded_model),
    (optimizer_comparison, "build_profile_run_label", build_nf4_profile_run_label),
)


@contextmanager
def use_nf4_loading_path() -> Generator[None]:
    original_values = [
        (module, attribute_name, getattr(module, attribute_name))
        for module, attribute_name, _ in NF4_LOADING_REPLACEMENTS
    ]
    try:
        for module, attribute_name, replacement in NF4_LOADING_REPLACEMENTS:
            setattr(module, attribute_name, replacement)
        yield
    finally:
        for module, attribute_name, original_value in original_values:
            setattr(module, attribute_name, original_value)


def run_nf4_profile_attempt(
    settings: SftRunSettings,
    tokenizer: PreTrainedTokenizerBase,
    prepared: PreparedData,
    environment: SessionReport,
) -> ProfileAttemptResult:
    with use_nf4_loading_path():
        return run_profile_attempt(settings, tokenizer, prepared, environment)


def run_nf4_optimizer_comparison(
    settings: SftRunSettings,
    tokenizer: PreTrainedTokenizerBase,
    prepared: PreparedData,
    session_report: SessionReport,
    attempt_result: ProfileAttemptResult | None,
) -> OptimizerComparison:
    with use_nf4_loading_path():
        return run_optimizer_comparison(
            settings, tokenizer, prepared, session_report, attempt_result
        )


def find_resume_run_manifest_path(
    settings: SftRunSettings, attempt_result: ProfileAttemptResult | None
) -> Path | None:
    if settings.resume_run_dir:
        return build_run_paths(
            settings.resume_run_dir, settings.output_root
        ).run_manifest_path
    if attempt_result is None:
        return None
    return attempt_result.run_paths.run_manifest_path


def record_resume_model_load_oom(run_manifest_path: Path) -> None:
    peak_vram = read_peak_vram(RESUME_PEAK_VRAM_BASIS_WITH_LOAD)
    update_run_manifest(
        run_manifest_path,
        {
            "status": "failed",
            "failure_stage": RESUME_MODEL_LOAD_FAILURE_STAGE,
            "peak_vram_gib": peak_vram["peak_reserved_gib"],
            "peak_vram_basis": peak_vram["basis"],
        },
    )


def resume_nf4_run(
    settings: SftRunSettings,
    tokenizer: PreTrainedTokenizerBase,
    prepared: PreparedData,
    environment: SessionReport,
    attempt_result: ProfileAttemptResult | None,
) -> ResumeResult:
    with use_nf4_loading_path():
        try:
            return resume_run(
                settings, tokenizer, prepared, environment, attempt_result
            )
        except RuntimeError as error:
            run_manifest_path = find_resume_run_manifest_path(settings, attempt_result)
            if not is_out_of_memory_error(error) or run_manifest_path is None:
                raise
            record_resume_model_load_oom(run_manifest_path)
            raise


def verify_nf4_local_reload(
    settings: SftRunSettings, run_paths: RunPaths, prepared: PreparedData
) -> GenerationResult:
    with use_nf4_loading_path():
        return verify_local_reload(settings, run_paths, prepared)


def verify_nf4_hub_reload(
    settings: SftRunSettings, run_paths: RunPaths, prepared: PreparedData
) -> HubReloadResult | HubSkipped:
    with use_nf4_loading_path():
        return verify_hub_reload(settings, run_paths, prepared)
