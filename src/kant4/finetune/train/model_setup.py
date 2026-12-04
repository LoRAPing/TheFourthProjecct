import gc
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Literal, Protocol, TypedDict

import torch
from peft import PeftModel
from transformers import (
    AutoConfig,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from .hub_publishing import COMMIT_SHA_PATTERN, configure_hub_timeout
from .session_check import FreeVramReport, read_free_vram
from .settings import SftRunSettings, TrainProfile, resolve_tokenizer_source

LINEAR_8BIT_CLASS_NAME = "Linear8bitLt"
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
    load_in_8bit: bool
    load_in_4bit: bool
    linear_8bit_module_count: int
    int8_weight_module_count: int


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


def _has_int8_weight(module: torch.nn.Module) -> bool:
    weight = getattr(module, "weight", None)
    return isinstance(weight, torch.Tensor) and weight.dtype == torch.int8


def describe_quantization(model: ConfiguredModule) -> QuantizationReport:
    config_values = _read_quantization_config(model)
    linear_8bit_modules = [
        module
        for module in model.modules()
        if type(module).__name__ == LINEAR_8BIT_CLASS_NAME
    ]
    return QuantizationReport(
        load_in_8bit=config_values.get("load_in_8bit") is True,
        load_in_4bit=config_values.get("load_in_4bit") is True,
        linear_8bit_module_count=len(linear_8bit_modules),
        int8_weight_module_count=sum(
            1 for module in linear_8bit_modules if _has_int8_weight(module)
        ),
    )


def read_max_position_embeddings(settings: SftRunSettings) -> int:
    model_config = AutoConfig.from_pretrained(
        settings.model_id, revision=settings.model_revision
    )
    max_position_embeddings = getattr(model_config, "max_position_embeddings", None)
    if not isinstance(max_position_embeddings, int):
        raise ValueError(
            f"{settings.model_id} 설정에서 max_position_embeddings 를 읽지 못했다"
            f"({max_position_embeddings!r}). 학습 길이를 검증할 수 없어 로드를 "
            "멈춘다. settings.model_id·model_revision 을 확인한다."
        )
    return max_position_embeddings


def reject_unsupported_sequence_length(
    settings: SftRunSettings, max_seq_length: int
) -> None:
    max_position_embeddings = read_max_position_embeddings(settings)
    if max_seq_length > max_position_embeddings:
        raise ValueError(
            f"학습 길이 {max_seq_length} 토큰이 {settings.model_id} 의 "
            f"max_position_embeddings {max_position_embeddings} 를 넘는다. "
            "1번 설정 셀에서 include_over_limit_samples=False 로 "
            "max_total_tokens 를 넘는 행을 제외한 뒤 다시 실행한다."
        )


def load_quantized_base_model(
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
        dtype=torch.bfloat16 if settings.bf16 else None,
        load_in_8bit=True,
        load_in_4bit=False,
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
    training_max_length: int,
) -> TrainingSession:
    base_model = load_quantized_base_model(settings, training_max_length)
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
