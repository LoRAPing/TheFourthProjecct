import hashlib
from pathlib import Path

from pydantic import SecretStr

from kant4.finetune.evaluate.eval_manifest import (
    EvalManifest,
    build_eval_manifest,
    build_eval_provenance,
)
from kant4.finetune.evaluate.eval_settings import build_judge_run_settings
from kant4.finetune.evaluate.judge_prompt_text import JUDGE_PROMPT_VERSION
from kant4.shared_model.types import ModelRef, ModelRole
from tests.finetune.evaluate.builders import SAMPLE_METRICS_DOCUMENT
from tests.finetune.evaluate.run_dir_builders import (
    SAMPLE_EXPERIMENT_ID,
    build_eval_inputs,
    build_eval_target,
    build_qa_record,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
API_KEY_MARKER = "judge-key-marker-value"


def test_build_eval_manifest_records_provenance_fields(tmp_path: Path) -> None:
    target = build_eval_target(tmp_path / "run")
    inputs = build_eval_inputs([target], [build_qa_record("q1")])
    judge_settings = build_judge_run_settings(
        inputs.settings, SecretStr(API_KEY_MARKER)
    )
    judge_model = ModelRef(role=ModelRole.JUDGE, model_name="judge-model")
    provenance = build_eval_provenance(
        inputs, judge_model, judge_settings, SAMPLE_METRICS_DOCUMENT, REPOSITORY_ROOT
    )
    manifest = build_eval_manifest(target, provenance)
    assert set(manifest) == EvalManifest.__required_keys__
    assert manifest["run_dir"] == str(target.run_dir)
    assert manifest["experiment_id"] == SAMPLE_EXPERIMENT_ID
    assert manifest["dev"]["file_sha256"] == "2" * 64
    assert manifest["dev"]["eval_rows"] == 1
    assert manifest["generation_config"] == target.generation_config
    assert manifest["judge"]["model_ref"]["model_name"] == "judge-model"
    assert manifest["judge"]["prompt_version"] == JUDGE_PROMPT_VERSION
    assert manifest["metrics_document_sha256"] == (
        hashlib.sha256(SAMPLE_METRICS_DOCUMENT.encode("utf-8")).hexdigest()
    )
    assert manifest["code_git_commit"] is not None
    assert API_KEY_MARKER not in str(manifest)
