from pathlib import Path

from pydantic import SecretStr

from kant4.finetune.evaluate.eval_conditions import (
    EvalConditions,
    build_generation_conditions,
    build_judging_conditions,
)
from kant4.finetune.evaluate.eval_length import apply_eval_length_to_target
from kant4.finetune.evaluate.eval_manifest import (
    EvalManifest,
    build_eval_manifest,
    build_eval_provenance,
)
from kant4.finetune.evaluate.eval_settings import build_judge_run_settings
from kant4.shared_model.types import ModelRef, ModelRole
from tests.finetune.evaluate.builders import SAMPLE_METRICS_DOCUMENT
from tests.finetune.evaluate.run_dir_builders import (
    SAMPLE_EVAL_LENGTH,
    SAMPLE_EXPERIMENT_ID,
    SAMPLE_TRAINING_MAX_TOTAL_TOKENS,
    build_eval_inputs,
    build_eval_target,
    build_qa_record,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
API_KEY_MARKER = "judge-key-marker-value"


def test_build_eval_manifest_records_provenance_fields(tmp_path: Path) -> None:
    target = build_eval_target(tmp_path / "run", "nf4")
    inputs = build_eval_inputs([target], [build_qa_record("q1")])
    judge_settings = build_judge_run_settings(
        inputs.settings, SecretStr(API_KEY_MARKER)
    )
    judge_model = ModelRef(role=ModelRole.JUDGE, model_name="judge-model")
    provenance = build_eval_provenance(
        inputs, judge_model, judge_settings, SAMPLE_METRICS_DOCUMENT, REPOSITORY_ROOT
    )
    conditions = EvalConditions(
        generation=build_generation_conditions(
            apply_eval_length_to_target(target, SAMPLE_EVAL_LENGTH),
            inputs.dev_dataset,
            {},
        ),
        judging=build_judging_conditions(judge_settings, SAMPLE_METRICS_DOCUMENT),
    )
    manifest = build_eval_manifest(target, provenance, conditions)
    assert set(manifest) == EvalManifest.__required_keys__
    assert manifest["run_dir"] == str(target.run_dir)
    assert manifest["experiment_id"] == SAMPLE_EXPERIMENT_ID
    assert manifest["dev"]["eval_rows"] == 1
    assert manifest["conditions"] == conditions
    generation_config = manifest["conditions"]["generation"]["generation_config"]
    assert generation_config["quantization"] == "nf4"
    assert generation_config["include_over_limit_samples"] is True
    assert generation_config["training_max_total_tokens"] == (
        SAMPLE_TRAINING_MAX_TOTAL_TOKENS
    )
    assert generation_config["eval_length"] == SAMPLE_EVAL_LENGTH
    assert manifest["judge_model_ref"]["model_name"] == "judge-model"
    assert manifest["code_git_commit"] is not None
    assert API_KEY_MARKER not in str(manifest)
