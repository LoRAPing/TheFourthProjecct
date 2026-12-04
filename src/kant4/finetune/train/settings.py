from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, TypedDict

DatasetType = Literal["raw_test", "curated"]

DATASET_TYPES: tuple[DatasetType, ...] = ("raw_test", "curated")

ReportTarget = Literal["none", "wandb"]

TrainingStage = Literal["smoke", "final"]

TRAINING_STAGES: tuple[TrainingStage, ...] = ("smoke", "final")

REPORT_TARGETS: tuple[ReportTarget, ...] = ("none", "wandb")

DEFAULT_LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

INVALID_RUN_NAME_PREFIXES = ("", ".", "..")
PATH_SEPARATORS = ("/", "\\")

TRAIN_SAMPLING_STRATEGY = "sequential"
QUANTIZATION_TYPE = "int8"


@dataclass(frozen=True)
class TrainProfile:
    micro_batch_size: int
    gradient_accumulation_steps: int
    lora_rank: int
    lora_alpha: int


class ProfileRecord(TypedDict):
    micro_batch_size: int
    gradient_accumulation_steps: int
    lora_rank: int
    lora_alpha: int


@dataclass(frozen=True, kw_only=True)
class SftRunSettings:
    run_name_prefix: str = "lora-sft"
    dataset_path: str
    dataset_type: DatasetType
    dataset_version: str | None = None
    field_mapping: Mapping[str, str] = field(default_factory=dict[str, str])
    training_stage: TrainingStage = "smoke"
    index_chunks_path: str | None = None
    output_root: str = "/content/drive/MyDrive/TheFourthProjecct/finetune_runs"
    resume_run_dir: str | None = None
    model_id: str = "unsloth/Qwen3-14B"
    model_revision: str | None = None
    tokenizer_id: str | None = None
    tokenizer_revision: str | None = None
    use_exact_model_name: bool = True
    max_total_tokens: int = 4096
    include_over_limit_samples: bool = True
    learning_rate: float = 1e-4
    lora_dropout: float = 0.0
    lora_target_modules: tuple[str, ...] = DEFAULT_LORA_TARGET_MODULES
    optimizer: str = "adamw_torch"
    gradient_checkpointing: str = "unsloth"
    bf16: bool = True
    seed: int = 3407
    data_seed: int = 3407
    total_steps: int = 3
    save_steps: int = 2
    stop_after_checkpoint_step: int | None = 2
    max_train_samples: int | None = None
    min_valid_samples: int = 8
    long_sample_min_tokens: int = 3687
    end_of_turn_token: str = "<|im_end|>"
    enable_thinking: bool = False
    max_new_tokens: int = 512
    min_new_tokens: int = 64
    micro_batch_size: int = 8
    gradient_accumulation_steps: int = 2
    lora_rank: int = 64
    lora_alpha: int = 64
    hub_repo_id: str | None = None
    hub_branch: str | None = None
    hub_token_secret_name: str = "HF_TOKEN"
    hub_timeout_seconds: float = 60.0
    comparison_optimizers: tuple[str, ...] = ("adamw_torch", "adamw_8bit")
    comparison_steps: int = 25
    report_to: ReportTarget = "none"
    wandb_project: str = "kant4-qlora-sft"
    wandb_api_key_secret_name: str = "WANDB_API_KEY"
    wandb_timeout_seconds: float = 90.0

    def __post_init__(self) -> None:
        if self.run_name_prefix in INVALID_RUN_NAME_PREFIXES or any(
            separator in self.run_name_prefix for separator in PATH_SEPARATORS
        ):
            raise ValueError(
                "run_name_prefix 는 결과 폴더 이름이라 비우거나 '/'·'\\' 를 넣거나 "
                f"'.'·'..' 로 둘 수 없다: {self.run_name_prefix!r}"
            )
        if self.dataset_type not in DATASET_TYPES:
            raise ValueError(
                f"dataset_type 은 {DATASET_TYPES} 중 하나여야 한다: "
                f"{self.dataset_type!r}"
            )
        if self.report_to not in REPORT_TARGETS:
            raise ValueError(
                f"report_to 는 {REPORT_TARGETS} 중 하나여야 한다: {self.report_to!r}"
            )
        self._reject_unusable_training_stage()

    def _reject_unusable_training_stage(self) -> None:
        if self.training_stage not in TRAINING_STAGES:
            raise ValueError(
                f"training_stage 는 {TRAINING_STAGES} 중 하나여야 한다: "
                f"{self.training_stage!r}"
            )
        if self.training_stage == "final" and not self.index_chunks_path:
            raise ValueError(
                "training_stage='final' 은 학습 행의 출처 이름을 실제 색인과 대조한 뒤 "
                "확인된 행만 쓰므로 index_chunks_path 에 색인 JSON 파일"
                "(JsonFileIndexStore 가 쓰는 <index_name>.json) 경로를 적어야 한다. "
                "출처 이름을 확인하지 않는 스모크 검증이면 "
                "training_stage='smoke' 로 둔다."
            )


@dataclass(frozen=True)
class TokenizerSource:
    tokenizer_id: str
    tokenizer_revision: str | None


def resolve_tokenizer_source(settings: SftRunSettings) -> TokenizerSource:
    if settings.tokenizer_id is not None:
        return TokenizerSource(settings.tokenizer_id, settings.tokenizer_revision)
    if settings.tokenizer_revision is not None:
        return TokenizerSource(settings.model_id, settings.tokenizer_revision)
    return TokenizerSource(settings.model_id, settings.model_revision)


class ActualConfig(TypedDict):
    max_total_tokens: int
    training_max_length: int
    micro_batch_size: int
    gradient_accumulation_steps: int
    target_effective_batch_size: int
    lora_rank: int
    lora_alpha: int
    lora_dropout: float
    lora_target_modules: list[str]
    learning_rate: float
    total_steps: int
    save_steps: int
    bf16: bool
    gradient_checkpointing: str
    optimizer: str
    seed: int
    data_seed: int
    train_sampling_strategy: str
    quantization: str
    max_train_samples: int | None
    model_id: str
    model_revision: str | None
    tokenizer_id: str
    tokenizer_revision: str | None
    use_exact_model_name: bool


def build_train_profile(settings: SftRunSettings) -> TrainProfile:
    return TrainProfile(
        micro_batch_size=settings.micro_batch_size,
        gradient_accumulation_steps=settings.gradient_accumulation_steps,
        lora_rank=settings.lora_rank,
        lora_alpha=settings.lora_alpha,
    )


def build_profile_record(profile: TrainProfile) -> ProfileRecord:
    return ProfileRecord(
        micro_batch_size=profile.micro_batch_size,
        gradient_accumulation_steps=profile.gradient_accumulation_steps,
        lora_rank=profile.lora_rank,
        lora_alpha=profile.lora_alpha,
    )


def build_actual_config(
    settings: SftRunSettings, profile: TrainProfile, training_max_length: int
) -> ActualConfig:
    tokenizer_source = resolve_tokenizer_source(settings)
    return ActualConfig(
        max_total_tokens=settings.max_total_tokens,
        training_max_length=training_max_length,
        micro_batch_size=profile.micro_batch_size,
        gradient_accumulation_steps=profile.gradient_accumulation_steps,
        target_effective_batch_size=profile.micro_batch_size
        * profile.gradient_accumulation_steps,
        lora_rank=profile.lora_rank,
        lora_alpha=profile.lora_alpha,
        lora_dropout=settings.lora_dropout,
        lora_target_modules=list(settings.lora_target_modules),
        learning_rate=settings.learning_rate,
        total_steps=settings.total_steps,
        save_steps=settings.save_steps,
        bf16=settings.bf16,
        gradient_checkpointing=settings.gradient_checkpointing,
        optimizer=settings.optimizer,
        seed=settings.seed,
        data_seed=settings.data_seed,
        train_sampling_strategy=TRAIN_SAMPLING_STRATEGY,
        quantization=QUANTIZATION_TYPE,
        max_train_samples=settings.max_train_samples,
        model_id=settings.model_id,
        model_revision=settings.model_revision,
        tokenizer_id=tokenizer_source.tokenizer_id,
        tokenizer_revision=tokenizer_source.tokenizer_revision,
        use_exact_model_name=settings.use_exact_model_name,
    )
