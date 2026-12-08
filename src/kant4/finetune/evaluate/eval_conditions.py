import hashlib
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TypedDict

from kant4.finetune.evaluate.dev_input import DevDataset
from kant4.finetune.evaluate.eval_storage import (
    EvalPaths,
    has_file_content,
)
from kant4.finetune.evaluate.experiment_loader import (
    EvalLengthRecord,
    EvalTarget,
    GenerationConfigRecord,
)
from kant4.finetune.evaluate.judge_prompt_text import JUDGE_PROMPT_VERSION
from kant4.finetune.evaluate.judge_settings import JudgeRunSettings
from kant4.finetune.train.jsonl_source import JsonObject, JsonValue
from kant4.finetune.train.manifests import write_json_atomically

GENERATION_SECTION = "generation"
JUDGING_SECTION = "judging"
GENERATION_CONFIG_KEY = "generation_config"
EVAL_LENGTH_KEY = "eval_length"
ARCHIVED_JUDGEMENTS_TIME_FORMAT = "%Y%m%dT%H%M%SZ"


class GenerationConditions(TypedDict):
    dev_file_sha256: str
    field_mapping: dict[str, str]
    final_adapter_file_sha256: dict[str, str]
    generation_config: GenerationConfigRecord


class JudgingConditions(TypedDict):
    judge_model_name: str
    judge_transport: str
    judge_prompt_version: str
    metrics_document_sha256: str
    judge_max_new_tokens: int
    judge_temperature: float | None


class EvalConditions(TypedDict):
    generation: GenerationConditions
    judging: JudgingConditions | None


class EvalConditionsMismatchError(ValueError):
    pass


def compute_text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_generation_conditions(
    target: EvalTarget, dev_dataset: DevDataset, field_mapping: Mapping[str, str]
) -> GenerationConditions:
    return GenerationConditions(
        dev_file_sha256=dev_dataset.file_sha256,
        field_mapping=dict(field_mapping),
        final_adapter_file_sha256=dict(target.final_adapter_file_sha256),
        generation_config=target.generation_config,
    )


def build_judging_conditions(
    judge_settings: JudgeRunSettings, metrics_document: str
) -> JudgingConditions:
    return JudgingConditions(
        judge_model_name=judge_settings.endpoint.model_name,
        judge_transport=judge_settings.endpoint.transport.value,
        judge_prompt_version=JUDGE_PROMPT_VERSION,
        metrics_document_sha256=compute_text_sha256(metrics_document),
        judge_max_new_tokens=judge_settings.max_new_tokens,
        judge_temperature=judge_settings.temperature,
    )


def convert_conditions_to_json(conditions: Mapping[str, object]) -> JsonObject:
    converted: JsonValue = json.loads(json.dumps(conditions, ensure_ascii=False))
    if not isinstance(converted, dict):
        raise TypeError("평가 조건을 JSON 객체로 바꾸지 못했다")
    return converted


def read_recorded_conditions(conditions_path: Path) -> JsonObject | None:
    if not conditions_path.is_file():
        return None
    try:
        recorded: JsonValue = json.loads(conditions_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise EvalConditionsMismatchError(
            f"{conditions_path} 를 JSON 으로 읽지 못했다: {error.msg}"
        ) from error
    if not isinstance(recorded, dict) or not isinstance(
        recorded.get(GENERATION_SECTION), dict
    ):
        raise EvalConditionsMismatchError(
            f"{conditions_path} 에 생성 조건({GENERATION_SECTION}) 기록이 없다"
        )
    return recorded


def flatten_json_value(value: JsonValue, key_prefix: str) -> dict[str, JsonValue]:
    if not isinstance(value, dict) or not value:
        return {key_prefix: value}
    flattened: dict[str, JsonValue] = {}
    for key, child_value in value.items():
        child_key = f"{key_prefix}.{key}" if key_prefix else key
        flattened.update(flatten_json_value(child_value, child_key))
    return flattened


def describe_flattened_value(values: Mapping[str, JsonValue], key: str) -> str:
    return repr(values[key]) if key in values else "없음"


def describe_condition_differences(
    recorded_section: JsonValue, current_section: JsonValue
) -> list[str]:
    recorded_values = flatten_json_value(recorded_section, "")
    current_values = flatten_json_value(current_section, "")
    return [
        f"{key}: 기록 {describe_flattened_value(recorded_values, key)} / "
        f"지금 {describe_flattened_value(current_values, key)}"
        for key in sorted(recorded_values.keys() | current_values.keys())
        if (key in recorded_values) != (key in current_values)
        or recorded_values.get(key) != current_values.get(key)
    ]


def format_differences(differences: list[str]) -> str:
    return "\n".join(f"  - {difference}" for difference in differences)


def find_existing_result_names(eval_paths: EvalPaths) -> list[str]:
    result_paths = [eval_paths.generations_path, eval_paths.judgements_path]
    return [path.name for path in result_paths if has_file_content(path)]


def read_conditions_of_existing_results(
    eval_paths: EvalPaths, existing_names: list[str]
) -> JsonObject:
    recorded = read_recorded_conditions(eval_paths.eval_conditions_path)
    if recorded is None:
        raise EvalConditionsMismatchError(
            f"{eval_paths.eval_dir} 에 결과 파일({', '.join(existing_names)})이 "
            f"있지만 조건 기록({eval_paths.eval_conditions_path.name})이 없다. "
            "이전 버전 코드로 만든 결과라 어떤 dev · 어댑터 · 채점 기준으로 "
            "만들었는지 확인할 수 없어 멈춘다. 1번 설정의 eval_dirname 을 새 "
            "이름으로 바꾸거나 기존 결과 폴더를 다른 이름으로 옮긴 뒤 다시 실행한다."
        )
    return recorded


def require_matching_generation_conditions(
    eval_paths: EvalPaths,
    recorded: JsonObject,
    current_generation: GenerationConditions,
) -> None:
    differences = describe_condition_differences(
        recorded.get(GENERATION_SECTION),
        convert_conditions_to_json(current_generation),
    )
    if differences:
        raise EvalConditionsMismatchError(
            f"{eval_paths.eval_dir} 의 결과는 지금과 다른 생성 조건으로 만들었다"
            f"({eval_paths.eval_conditions_path.name} 기록과 다름).\n"
            f"{format_differences(differences)}\n"
            "옛 답변 · 점수를 새 조건의 결과처럼 이어 쓰지 않도록 멈춘다. 새 "
            "조건으로 평가하려면 1번 설정의 eval_dirname 을 새 이름으로 바꾸거나 "
            "기존 결과 폴더를 다른 이름으로 옮긴다. 이어서 하려면 dev · "
            "field_mapping · 실행 폴더를 기록과 같게 되돌린다."
        )


def build_archived_judgements_name(moment: datetime) -> str:
    return (
        f"judgements.archived-{moment.strftime(ARCHIVED_JUDGEMENTS_TIME_FORMAT)}.jsonl"
    )


def require_matching_judging_conditions(
    eval_paths: EvalPaths,
    recorded: JsonObject,
    current_judging: JudgingConditions,
) -> None:
    recorded_judging = recorded.get(JUDGING_SECTION)
    current_json = convert_conditions_to_json(current_judging)
    differences = (
        ["채점 조건 기록 없음"]
        if recorded_judging is None
        else describe_condition_differences(recorded_judging, current_json)
    )
    if differences:
        archived_name = build_archived_judgements_name(datetime.now(UTC))
        raise EvalConditionsMismatchError(
            f"{eval_paths.judgements_path} 는 지금과 다른 채점 조건으로 매겼다"
            f"({eval_paths.eval_conditions_path.name} 기록과 다름).\n"
            f"{format_differences(differences)}\n"
            "다른 기준의 점수가 섞이지 않도록 멈춘다. 생성 결과는 그대로 두고 "
            f"지금 조건으로 다시 채점하려면 {eval_paths.judgements_path.name} 을 "
            f"다른 이름(예: {archived_name})으로 바꾼 뒤 7번부터 다시 실행한다. "
            "이어서 채점하려면 채점 설정을 기록과 같게 되돌린다."
        )


def read_recorded_eval_length(recorded: JsonObject) -> EvalLengthRecord | None:
    generation_section = recorded.get(GENERATION_SECTION)
    if not isinstance(generation_section, dict):
        return None
    generation_config = generation_section.get(GENERATION_CONFIG_KEY)
    if not isinstance(generation_config, dict):
        return None
    eval_length = generation_config.get(EVAL_LENGTH_KEY)
    if not isinstance(eval_length, dict):
        return None
    eval_max_total_tokens = eval_length.get("eval_max_total_tokens")
    dev_longest_prompt_length = eval_length.get("dev_longest_prompt_length")
    if not isinstance(eval_max_total_tokens, int) or not isinstance(
        dev_longest_prompt_length, int
    ):
        return None
    return EvalLengthRecord(
        eval_max_total_tokens=eval_max_total_tokens,
        dev_longest_prompt_length=dev_longest_prompt_length,
    )


def fill_unmeasured_eval_length_from_record(
    current_generation: GenerationConditions, recorded: JsonObject
) -> GenerationConditions:
    if current_generation["generation_config"]["eval_length"] is not None:
        return current_generation
    generation_config: GenerationConfigRecord = {
        **current_generation["generation_config"],
        "eval_length": read_recorded_eval_length(recorded),
    }
    return GenerationConditions(
        dev_file_sha256=current_generation["dev_file_sha256"],
        field_mapping=current_generation["field_mapping"],
        final_adapter_file_sha256=current_generation["final_adapter_file_sha256"],
        generation_config=generation_config,
    )


def write_eval_conditions(conditions_path: Path, conditions: EvalConditions) -> None:
    write_json_atomically(conditions_path, conditions)


def confirm_generation_conditions(
    eval_paths: EvalPaths, current_generation: GenerationConditions
) -> None:
    existing_names = find_existing_result_names(eval_paths)
    if existing_names:
        recorded = read_conditions_of_existing_results(eval_paths, existing_names)
        require_matching_generation_conditions(eval_paths, recorded, current_generation)
        return
    write_eval_conditions(
        eval_paths.eval_conditions_path,
        EvalConditions(generation=current_generation, judging=None),
    )


def confirm_judging_conditions(
    eval_paths: EvalPaths,
    current_generation: GenerationConditions,
    current_judging: JudgingConditions,
) -> EvalConditions:
    existing_names = find_existing_result_names(eval_paths)
    generation = current_generation
    if existing_names:
        recorded = read_conditions_of_existing_results(eval_paths, existing_names)
        generation = fill_unmeasured_eval_length_from_record(
            current_generation, recorded
        )
        require_matching_generation_conditions(eval_paths, recorded, generation)
        if has_file_content(eval_paths.judgements_path):
            require_matching_judging_conditions(eval_paths, recorded, current_judging)
    conditions = EvalConditions(generation=generation, judging=current_judging)
    write_eval_conditions(eval_paths.eval_conditions_path, conditions)
    return conditions
