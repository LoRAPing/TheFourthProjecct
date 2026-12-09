import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from kant4.finetune.evaluate.eval_storage import (
    FINAL_ADAPTER_DIRNAME,
    EvalPaths,
    EvalStorageError,
    build_eval_paths,
)
from kant4.finetune.train.chat_tokenization import compute_system_instruction_sha256
from kant4.finetune.train.conversation_turns import (
    compute_clarification_message_sha256,
)
from kant4.finetune.train.hub_publishing import find_missing_final_model_files
from kant4.finetune.train.jsonl_source import compute_file_sha256
from kant4.finetune.train.manifests import (
    DATASET_MANIFEST_FILENAME,
    RUN_MANIFEST_FILENAME,
    DatasetManifest,
    RunManifest,
    read_dataset_manifest,
    read_run_manifest,
)
from kant4.finetune.train.settings import (
    DATASET_TYPES,
    ActualConfig,
    DatasetType,
    SftRunSettings,
)
from kant4.rag.prompting import PROMPT_VERSION

COMPLETED_RUN_STATUS = "completed"
DEFAULTED_GENERATION_KEYS = (
    "end_of_turn_token",
    "enable_thinking",
    "max_new_tokens",
    "min_new_tokens",
)
INCLUDE_OVER_LIMIT_SAMPLES_KEY = "include_over_limit_samples"
MANIFEST_READ_ERRORS = (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError)
QUANTIZATION_CONFIG_KEY = "quantization"

EvalQuantization = Literal["int8", "nf4"]

SUPPORTED_EVAL_QUANTIZATIONS: tuple[EvalQuantization, ...] = ("int8", "nf4")


class TrainingPromptRecord(TypedDict):
    prompt_version: str
    system_instruction_sha256: str
    clarification_message_sha256: str


class EvalLengthRecord(TypedDict):
    eval_max_total_tokens: int
    dev_longest_prompt_length: int


class GenerationConfigRecord(TypedDict):
    model_id: str
    model_revision: str | None
    tokenizer_id: str | None
    tokenizer_revision: str | None
    use_exact_model_name: bool
    training_max_total_tokens: int
    include_over_limit_samples: bool
    eval_length: EvalLengthRecord | None
    bf16: bool
    end_of_turn_token: str
    enable_thinking: bool
    max_new_tokens: int
    min_new_tokens: int
    do_sample: bool
    quantization: EvalQuantization
    defaulted_keys: list[str]
    training_prompt: TrainingPromptRecord
    evaluated_model: NotRequired[Literal["base"]]


@dataclass(frozen=True)
class EvalTarget:
    run_dir: Path
    experiment_id: str
    final_adapter_dir: Path | None
    final_adapter_file_sha256: dict[str, str]
    generation_settings: SftRunSettings
    generation_config: GenerationConfigRecord
    eval_paths: EvalPaths


@dataclass(frozen=True)
class RejectedRunDir:
    run_dir: str
    reason: str


@dataclass(frozen=True)
class EvalTargetSelection:
    targets: list[EvalTarget]
    rejected: list[RejectedRunDir]


class RunDirNotEvaluableError(ValueError):
    pass


def read_dataset_type(dataset_type_text: str) -> DatasetType:
    for dataset_type in DATASET_TYPES:
        if dataset_type == dataset_type_text:
            return dataset_type
    raise RunDirNotEvaluableError(
        f"dataset_manifest 의 dataset_type 을 알 수 없다: {dataset_type_text!r}"
    )


def require_completed_training(run_manifest: RunManifest) -> None:
    training_steps = run_manifest["training_steps"]
    total_steps = run_manifest["actual_config"]["total_steps"]
    if (
        run_manifest["status"] != COMPLETED_RUN_STATUS
        or training_steps is None
        or training_steps < total_steps
    ):
        raise RunDirNotEvaluableError(
            f"학습이 완료되지 않았다(status={run_manifest['status']}, "
            f"training_steps={training_steps}/{total_steps})"
        )


def read_eval_quantization(actual_config: Mapping[str, object]) -> EvalQuantization:
    recorded_quantization = actual_config.get(QUANTIZATION_CONFIG_KEY)
    for quantization in SUPPORTED_EVAL_QUANTIZATIONS:
        if quantization == recorded_quantization:
            return quantization
    recorded_text = (
        "기록 없음"
        if QUANTIZATION_CONFIG_KEY not in actual_config
        else repr(recorded_quantization)
    )
    raise RunDirNotEvaluableError(
        "run_manifest 의 actual_config.quantization 으로 기반 모델을 올릴 수 없다"
        f"(기록 {recorded_text}, 지원하는 값 {list(SUPPORTED_EVAL_QUANTIZATIONS)}). "
        "학습 때와 같은 양자화로 평가하지 못해 이 폴더는 건너뛴다. "
        "lora_sft.ipynb(4bit) 나 lora_sft_8bit.ipynb 로 학습한 실행 폴더인지 확인한다."
    )


def read_recorded_include_over_limit_samples(
    dataset_manifest: Mapping[str, object],
) -> bool | None:
    if INCLUDE_OVER_LIMIT_SAMPLES_KEY not in dataset_manifest:
        return None
    recorded_value = dataset_manifest[INCLUDE_OVER_LIMIT_SAMPLES_KEY]
    if not isinstance(recorded_value, bool):
        raise RunDirNotEvaluableError(
            "dataset_manifest 의 include_over_limit_samples 가 true · false 가 "
            f"아니다({recorded_value!r}). 학습 길이 정책을 알 수 없어 이 폴더는 "
            "건너뛴다. 학습 노트북이 쓴 dataset_manifest.json 인지 확인한다."
        )
    return recorded_value


def build_generation_settings(
    actual_config: ActualConfig,
    dataset_type: DatasetType,
    dev_path: str,
    recorded_include_over_limit_samples: bool | None,
) -> SftRunSettings:
    generation_settings = SftRunSettings(
        dataset_path=dev_path,
        dataset_type=dataset_type,
        model_id=actual_config["model_id"],
        model_revision=actual_config["model_revision"],
        tokenizer_id=actual_config["tokenizer_id"],
        tokenizer_revision=actual_config["tokenizer_revision"],
        use_exact_model_name=actual_config["use_exact_model_name"],
        max_total_tokens=actual_config["max_total_tokens"],
        bf16=actual_config["bf16"],
        gradient_checkpointing=actual_config["gradient_checkpointing"],
    )
    if recorded_include_over_limit_samples is None:
        return generation_settings
    return replace(
        generation_settings,
        include_over_limit_samples=recorded_include_over_limit_samples,
    )


def list_defaulted_generation_keys(
    recorded_include_over_limit_samples: bool | None,
) -> list[str]:
    if recorded_include_over_limit_samples is None:
        return [*DEFAULTED_GENERATION_KEYS, INCLUDE_OVER_LIMIT_SAMPLES_KEY]
    return list(DEFAULTED_GENERATION_KEYS)


def build_current_training_prompt_record() -> TrainingPromptRecord:
    return TrainingPromptRecord(
        prompt_version=PROMPT_VERSION,
        system_instruction_sha256=compute_system_instruction_sha256(),
        clarification_message_sha256=compute_clarification_message_sha256(),
    )


def describe_training_prompt_differences(
    dataset_manifest: Mapping[str, object], current_prompt: Mapping[str, object]
) -> list[str]:
    differences: list[str] = []
    for prompt_key, current_value in current_prompt.items():
        recorded_value = dataset_manifest.get(prompt_key)
        if recorded_value == current_value:
            continue
        recorded_text = "기록 없음" if recorded_value is None else repr(recorded_value)
        differences.append(
            f"{prompt_key}: 학습 {recorded_text} / 지금 코드 {current_value!r}"
        )
    return differences


def require_training_prompt_match(
    dataset_manifest: DatasetManifest,
) -> TrainingPromptRecord:
    current_prompt = build_current_training_prompt_record()
    differences = describe_training_prompt_differences(dataset_manifest, current_prompt)
    if differences:
        raise RunDirNotEvaluableError(
            "dataset_manifest 의 학습 프롬프트가 지금 코드와 다르다("
            + "; ".join(differences)
            + "). 지금 코드로 생성하면 학습과 다른 프롬프트가 된다. 학습 때와 "
            "같은 프롬프트가 든 브랜치를 REPO_BRANCH 로 쓰거나 다시 학습한다."
        )
    return current_prompt


def build_generation_config_record(
    settings: SftRunSettings,
    training_prompt: TrainingPromptRecord,
    quantization: EvalQuantization,
    defaulted_keys: list[str],
) -> GenerationConfigRecord:
    return GenerationConfigRecord(
        model_id=settings.model_id,
        model_revision=settings.model_revision,
        tokenizer_id=settings.tokenizer_id,
        tokenizer_revision=settings.tokenizer_revision,
        use_exact_model_name=settings.use_exact_model_name,
        training_max_total_tokens=settings.max_total_tokens,
        include_over_limit_samples=settings.include_over_limit_samples,
        eval_length=None,
        bf16=settings.bf16,
        end_of_turn_token=settings.end_of_turn_token,
        enable_thinking=settings.enable_thinking,
        max_new_tokens=settings.max_new_tokens,
        min_new_tokens=settings.min_new_tokens,
        do_sample=False,
        quantization=quantization,
        defaulted_keys=defaulted_keys,
        training_prompt=training_prompt,
    )


def require_final_adapter(run_dir: Path) -> Path:
    final_adapter_dir = run_dir / FINAL_ADAPTER_DIRNAME
    if not final_adapter_dir.is_dir():
        raise RunDirNotEvaluableError(f"{FINAL_ADAPTER_DIRNAME}/ 가 없다")
    missing_files = find_missing_final_model_files(final_adapter_dir)
    if missing_files:
        raise RunDirNotEvaluableError(
            f"{FINAL_ADAPTER_DIRNAME}/ 에 파일이 없다: {missing_files}"
        )
    return final_adapter_dir


def compute_final_adapter_file_sha256(final_adapter_dir: Path) -> dict[str, str]:
    try:
        return {
            file_path.relative_to(final_adapter_dir).as_posix(): compute_file_sha256(
                file_path
            )
            for file_path in sorted(final_adapter_dir.rglob("*"))
            if file_path.is_file()
        }
    except OSError as error:
        raise RunDirNotEvaluableError(
            f"{FINAL_ADAPTER_DIRNAME}/ 파일 해시를 계산하지 못했다"
            f"({type(error).__name__}: {error})"
        ) from error


def read_eval_manifests(run_dir: Path) -> tuple[RunManifest, DatasetManifest]:
    try:
        return (
            read_run_manifest(run_dir / RUN_MANIFEST_FILENAME),
            read_dataset_manifest(run_dir / DATASET_MANIFEST_FILENAME),
        )
    except MANIFEST_READ_ERRORS as error:
        raise RunDirNotEvaluableError(
            f"매니페스트를 읽지 못했다({type(error).__name__}: {error})"
        ) from error


def load_eval_target(run_dir: Path, dev_path: str, eval_dirname: str) -> EvalTarget:
    run_manifest, dataset_manifest = read_eval_manifests(run_dir)
    dataset_type = read_dataset_type(dataset_manifest["dataset_type"])
    training_prompt = require_training_prompt_match(dataset_manifest)
    recorded_include_over_limit_samples = read_recorded_include_over_limit_samples(
        dataset_manifest
    )
    try:
        require_completed_training(run_manifest)
        generation_settings = build_generation_settings(
            run_manifest["actual_config"],
            dataset_type,
            dev_path,
            recorded_include_over_limit_samples,
        )
    except KeyError as error:
        raise RunDirNotEvaluableError(
            f"run_manifest 에 생성 설정 필드가 없다({error})"
        ) from error
    quantization = read_eval_quantization(run_manifest["actual_config"])
    final_adapter_dir = require_final_adapter(run_dir)
    eval_paths = build_eval_paths(run_dir, eval_dirname)
    return EvalTarget(
        run_dir=run_dir,
        experiment_id=run_manifest["experiment_id"],
        final_adapter_dir=final_adapter_dir,
        final_adapter_file_sha256=compute_final_adapter_file_sha256(final_adapter_dir),
        generation_settings=generation_settings,
        generation_config=build_generation_config_record(
            generation_settings,
            training_prompt,
            quantization,
            list_defaulted_generation_keys(recorded_include_over_limit_samples),
        ),
        eval_paths=eval_paths,
    )


def select_eval_targets(
    run_dirs: Sequence[str], dev_path: str, eval_dirname: str
) -> EvalTargetSelection:
    targets: list[EvalTarget] = []
    rejected: list[RejectedRunDir] = []
    for run_dir in run_dirs:
        try:
            targets.append(load_eval_target(Path(run_dir), dev_path, eval_dirname))
        except (RunDirNotEvaluableError, EvalStorageError) as error:
            rejected.append(RejectedRunDir(run_dir=run_dir, reason=str(error)))
    if not targets:
        raise RunDirNotEvaluableError(
            f"평가할 수 있는 실행 폴더가 없다: {[item.reason for item in rejected]}"
        )
    return EvalTargetSelection(targets=targets, rejected=rejected)
