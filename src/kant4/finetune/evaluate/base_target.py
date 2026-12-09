from dataclasses import dataclass
from pathlib import Path

from kant4.finetune.evaluate.dev_input import load_dev_dataset, select_eval_records
from kant4.finetune.evaluate.eval_preparation import EvalInputs
from kant4.finetune.evaluate.eval_settings import DevEvalCommonSettings
from kant4.finetune.evaluate.eval_storage import build_eval_paths
from kant4.finetune.evaluate.experiment_loader import (
    SUPPORTED_EVAL_QUANTIZATIONS,
    EvalQuantization,
    EvalTarget,
    GenerationConfigRecord,
    build_current_training_prompt_record,
    build_generation_config_record,
)
from kant4.finetune.train.settings import DatasetType, SftRunSettings

BOTH_BASE_QUANTIZATIONS = "both"
BASE_QUANTIZATION_CHOICES = (BOTH_BASE_QUANTIZATIONS, "nf4", "int8")
BOTH_EXPANDED_QUANTIZATIONS: tuple[EvalQuantization, ...] = ("nf4", "int8")
DEFAULT_BASE_OUTPUT_DIR = "/content/drive/MyDrive/TheFourthProjecct/finetune_runs/base"
BASE_RUN_NAME_PREFIX = "base"
BASE_DEV_DATASET_TYPE: DatasetType = "curated"
MODEL_ID_SEPARATOR = "/"


@dataclass(frozen=True, kw_only=True)
class BaseModelEvalSettings(DevEvalCommonSettings):
    base_quantization: str = BOTH_BASE_QUANTIZATIONS
    base_output_dir: str = DEFAULT_BASE_OUTPUT_DIR

    def __post_init__(self) -> None:
        super().__post_init__()
        expand_base_quantizations(self.base_quantization)
        if not self.base_output_dir.strip():
            raise ValueError(
                "base_output_dir 가 비어 있다. "
                "1번 설정 셀에 결과를 저장할 폴더를 적는다."
            )


def expand_base_quantizations(base_quantization: str) -> tuple[EvalQuantization, ...]:
    if base_quantization == BOTH_BASE_QUANTIZATIONS:
        return BOTH_EXPANDED_QUANTIZATIONS
    for quantization in SUPPORTED_EVAL_QUANTIZATIONS:
        if quantization == base_quantization:
            return (quantization,)
    raise ValueError(
        f"BASE_QUANTIZATION 은 {list(BASE_QUANTIZATION_CHOICES)} 중 하나여야 한다: "
        f"{base_quantization!r}. 1번 설정 셀의 BASE_QUANTIZATION 을 고친다."
    )


def build_base_generation_settings(dev_path: str) -> SftRunSettings:
    return SftRunSettings(dataset_path=dev_path, dataset_type=BASE_DEV_DATASET_TYPE)


def build_base_experiment_id(model_id: str, quantization: EvalQuantization) -> str:
    model_name = model_id.rsplit(MODEL_ID_SEPARATOR, 1)[-1]
    return f"{BASE_RUN_NAME_PREFIX}-{model_name}-{quantization}"


def build_base_generation_config(
    generation_settings: SftRunSettings, quantization: EvalQuantization
) -> GenerationConfigRecord:
    generation_config = build_generation_config_record(
        generation_settings, build_current_training_prompt_record(), quantization, []
    )
    generation_config["evaluated_model"] = "base"
    return generation_config


def build_base_eval_target(
    settings: BaseModelEvalSettings, quantization: EvalQuantization
) -> EvalTarget:
    generation_settings = build_base_generation_settings(settings.dev_path)
    run_dir = Path(settings.base_output_dir) / f"{BASE_RUN_NAME_PREFIX}-{quantization}"
    return EvalTarget(
        run_dir=run_dir,
        experiment_id=build_base_experiment_id(
            generation_settings.model_id, quantization
        ),
        final_adapter_dir=None,
        final_adapter_file_sha256={},
        generation_settings=generation_settings,
        generation_config=build_base_generation_config(
            generation_settings, quantization
        ),
        eval_paths=build_eval_paths(run_dir, settings.eval_dirname),
    )


def build_base_eval_targets(settings: BaseModelEvalSettings) -> list[EvalTarget]:
    return [
        build_base_eval_target(settings, quantization)
        for quantization in expand_base_quantizations(settings.base_quantization)
    ]


def prepare_base_eval_inputs(settings: BaseModelEvalSettings) -> EvalInputs:
    dev_dataset = load_dev_dataset(settings.dev_path, settings.field_mapping)
    return EvalInputs(
        settings=settings,
        dev_dataset=dev_dataset,
        records=select_eval_records(dev_dataset, settings.max_eval_rows),
        targets=build_base_eval_targets(settings),
        rejected_run_dirs=[],
    )
