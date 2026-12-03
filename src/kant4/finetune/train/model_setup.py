"""Unsloth로 기반 모델을 4bit로 로드하고 LoRA를 붙임. 모델·토크나이저 식별, 
학습 가능 파라미터 확인, GPU 메모리 해제"""

import gc
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Literal, Protocol, TypedDict

import torch
from peft import PeftModel
from transformers import AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from .hub_publishing import COMMIT_SHA_PATTERN, configure_hub_timeout
from .session_check import FreeVramReport, read_free_vram
from .settings import SftRunSettings, TrainProfile, resolve_tokenizer_source

LINEAR_4BIT_CLASS_NAME = "Linear4bit"
LORA_PARAMETER_MARKER = "lora_"
LORA_BIAS = "none"
TOKENIZER_PROBE_TEXT = (
    "<|im_start|>user\n"
    "2026년 3분기 영업이익은 1,234억 원으로 전년 대비 5.6% 늘었다.<|im_end|>\n"
)


class ConfiguredModule(Protocol):
    @property
    def config(self) -> object: ...

    def modules(self) -> Iterator[torch.nn.Module]: ...


@dataclass(frozen=True)
class WeightIdentity:
    repo_id: str | None
    revision: str | None


class QuantizationReport(TypedDict):
    load_in_4bit: bool
    quant_type: str | None
    compute_dtype: str | None
    double_quant: bool | None
    linear_4bit_module_count: int


class TrainableParameterReport(TypedDict):
    trainable_parameters: int
    total_parameters: int
    trainable_tensor_count: int
    only_lora_trainable: bool


@dataclass(frozen=True)
class LoadedBaseModel:
    model: PreTrainedModel
    loader_tokenizer: PreTrainedTokenizerBase
    weight_identity: WeightIdentity
    quantization_report: QuantizationReport


@dataclass
class TrainingSession:
    model: PeftModel | None
    weight_identity: WeightIdentity
    quantization_report: QuantizationReport
    trainable_report: TrainableParameterReport


def load_approved_tokenizer(settings: SftRunSettings) -> PreTrainedTokenizerBase:
    configure_hub_timeout(settings.hub_timeout_seconds)
    tokenizer_source = resolve_tokenizer_source(settings)
    approved_tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
        tokenizer_source.tokenizer_id, revision=tokenizer_source.tokenizer_revision
    )
    return approved_tokenizer


def read_weight_identity(model: ConfiguredModule) -> WeightIdentity:
    repo_id = getattr(model.config, "_name_or_path", None)
    commit_hash = getattr(model.config, "_commit_hash", None)
    return WeightIdentity(
        repo_id=repo_id if isinstance(repo_id, str) and repo_id else None,
        revision=(
            commit_hash
            if isinstance(commit_hash, str)
            and COMMIT_SHA_PATTERN.fullmatch(commit_hash)
            else None
        ),
    )


def judge_base_weights_restore(
    trained: WeightIdentity, reloaded: WeightIdentity
) -> Literal["passed", "unverified", "mismatch"]:
    identity_pairs = (
        (trained.repo_id, reloaded.repo_id),
        (trained.revision, reloaded.revision),
    )
    if any(
        trained_value is not None
        and reloaded_value is not None
        and trained_value != reloaded_value
        for trained_value, reloaded_value in identity_pairs
    ):
        return "mismatch"
    if any(None in identity_pair for identity_pair in identity_pairs):
        return "unverified"
    return "passed"


def _read_quantization_config(model: ConfiguredModule) -> Mapping[str, object]:
    quantization_config = getattr(model.config, "quantization_config", None)
    if quantization_config is None:
        return {}
    if isinstance(quantization_config, Mapping):
        return quantization_config
    config_values: dict[str, object] = quantization_config.to_dict()
    return config_values


def _read_optional_text(config_values: Mapping[str, object], key: str) -> str | None:
    config_value = config_values.get(key)
    return None if config_value is None else str(config_value)


def describe_quantization(model: ConfiguredModule) -> QuantizationReport:
    config_values = _read_quantization_config(model)
    double_quant = config_values.get("bnb_4bit_use_double_quant")
    return QuantizationReport(
        load_in_4bit=config_values.get("load_in_4bit") is True,
        quant_type=_read_optional_text(config_values, "bnb_4bit_quant_type"),
        compute_dtype=_read_optional_text(config_values, "bnb_4bit_compute_dtype"),
        double_quant=double_quant if isinstance(double_quant, bool) else None,
        linear_4bit_module_count=sum(
            1
            for module in model.modules()
            if type(module).__name__ == LINEAR_4BIT_CLASS_NAME
        ),
    )


def load_quantized_base_model(settings: SftRunSettings) -> LoadedBaseModel:
    from unsloth import FastLanguageModel

    configure_hub_timeout(settings.hub_timeout_seconds)
    loaded_model: PreTrainedModel
    loader_tokenizer: PreTrainedTokenizerBase
    loaded_model, loader_tokenizer = FastLanguageModel.from_pretrained(
        model_name=settings.model_id,
        revision=settings.model_revision,
        max_seq_length=settings.max_total_tokens,
        dtype=torch.bfloat16 if settings.bf16 else None,
        load_in_4bit=True,
        use_exact_model_name=settings.use_exact_model_name,
        use_gradient_checkpointing=settings.gradient_checkpointing,
    )
    return LoadedBaseModel(
        model=loaded_model,
        loader_tokenizer=loader_tokenizer,
        weight_identity=read_weight_identity(loaded_model),
        quantization_report=describe_quantization(loaded_model),
    )


def verify_loader_tokenizer_matches(
    approved_tokenizer: PreTrainedTokenizerBase,
    loader_tokenizer: PreTrainedTokenizerBase,
) -> bool:
    return (
        approved_tokenizer.chat_template == loader_tokenizer.chat_template
        and len(approved_tokenizer) == len(loader_tokenizer)
        and approved_tokenizer.encode(TOKENIZER_PROBE_TEXT, add_special_tokens=False)
        == loader_tokenizer.encode(TOKENIZER_PROBE_TEXT, add_special_tokens=False)
    )


def attach_lora_adapter(
    model: PreTrainedModel, profile: TrainProfile, settings: SftRunSettings
) -> PeftModel:
    from unsloth import FastLanguageModel

    lora_model: PeftModel = FastLanguageModel.get_peft_model(
        model,
        r=profile.lora_rank,
        target_modules=list(settings.lora_target_modules),
        lora_alpha=profile.lora_alpha,
        lora_dropout=settings.lora_dropout,
        bias=LORA_BIAS,
        use_gradient_checkpointing=settings.gradient_checkpointing,
        random_state=settings.seed,
    )
    return lora_model


def summarize_trainable_parameters(model: PeftModel) -> TrainableParameterReport:
    trainable_names = [
        parameter_name
        for parameter_name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    trainable_parameters, total_parameters = model.get_nb_trainable_parameters()
    return TrainableParameterReport(
        trainable_parameters=trainable_parameters,
        total_parameters=total_parameters,
        trainable_tensor_count=len(trainable_names),
        only_lora_trainable=bool(trainable_names)
        and all(
            LORA_PARAMETER_MARKER in parameter_name
            for parameter_name in trainable_names
        ),
    )


def load_training_session(
    settings: SftRunSettings,
    profile: TrainProfile,
    approved_tokenizer: PreTrainedTokenizerBase,
) -> TrainingSession:
    base_model = load_quantized_base_model(settings)
    if not verify_loader_tokenizer_matches(
        approved_tokenizer, base_model.loader_tokenizer
    ):
        raise ValueError(
            "Unsloth 로더가 돌려준 토크나이저가 승인된 토크나이저와 다르다. "
            "settings 의 tokenizer_id·tokenizer_revision 과 "
            "model_id·model_revision 을 확인한다."
        )
    lora_model = attach_lora_adapter(base_model.model, profile, settings)
    return TrainingSession(
        model=lora_model,
        weight_identity=base_model.weight_identity,
        quantization_report=base_model.quantization_report,
        trainable_report=summarize_trainable_parameters(lora_model),
    )


def require_session_model(session: TrainingSession) -> PeftModel:
    if session.model is None:
        raise ValueError(
            "학습 모델이 이미 해제됐다. "
            "런타임을 다시 시작하고 resume_run_dir 로 재개한다."
        )
    return session.model


def release_gpu_memory() -> FreeVramReport:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return read_free_vram()


def release_training_session(session: TrainingSession) -> FreeVramReport:
    session.model = None
    return release_gpu_memory()
