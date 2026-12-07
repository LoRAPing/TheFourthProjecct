import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from kant4.finetune.evaluate import eval_storage, generation_runner
from kant4.finetune.evaluate.eval_conditions import EvalConditionsMismatchError
from kant4.finetune.evaluate.eval_storage import read_jsonl_records
from kant4.finetune.evaluate.experiment_loader import load_eval_target
from kant4.finetune.evaluate.generation_runner import run_dev_generation
from kant4.finetune.train import smoke_pipeline
from kant4.finetune.train.answer_generation import GenerationResult
from kant4.finetune.train.jsonl_source import QaRecord
from kant4.finetune.train.settings import SftRunSettings
from tests.finetune.evaluate.run_dir_builders import (
    SAMPLE_EVAL_DIRNAME,
    build_eval_inputs,
    build_eval_target,
    build_qa_record,
)


class FakeGenerationStack:
    def __init__(self, skipped_record_ids: frozenset[str] = frozenset()) -> None:
        self.loaded_adapters: list[Path] = []
        self.generated_record_ids: list[str | None] = []
        self.release_count = 0
        self.skipped_record_ids = skipped_record_ids

    def load_adapter(self, settings: SftRunSettings, adapter_dir: Path) -> object:
        self.loaded_adapters.append(adapter_dir)
        return SimpleNamespace(model="model", tokenizer="tokenizer")

    def generate(
        self, model: object, tokenizer: object, record: QaRecord, settings: object
    ) -> GenerationResult:
        self.generated_record_ids.append(record.record_id)
        skipped = record.record_id in self.skipped_record_ids
        return GenerationResult(
            record_id=record.record_id,
            prompt_length=10,
            max_new_tokens=0 if skipped else 512,
            skip_reason="예산 부족" if skipped else None,
            generated_token_count=0 if skipped else 5,
            stopped_by_end_token=not skipped,
            answer_text=None if skipped else '{"status": "answered"}',
            rag_json_valid=None if skipped else False,
            rag_json_error=None,
        )

    def release(self) -> None:
        self.release_count += 1


@pytest.fixture
def fake_stack(monkeypatch: pytest.MonkeyPatch) -> FakeGenerationStack:
    stack = FakeGenerationStack(frozenset({"q3"}))
    monkeypatch.setattr(
        generation_runner, "load_adapter_for_inference", stack.load_adapter
    )
    monkeypatch.setattr(generation_runner, "generate_answer", stack.generate)
    monkeypatch.setattr(generation_runner, "release_gpu_memory", stack.release)
    return stack


def test_run_dev_generation_appends_lines_and_releases_model(
    tmp_path: Path, fake_stack: FakeGenerationStack
) -> None:
    target = build_eval_target(tmp_path / "run")
    records = [build_qa_record(record_id) for record_id in ("q1", "q2", "q3")]
    reports = run_dev_generation(build_eval_inputs([target], records))
    lines = read_jsonl_records(target.eval_paths.generations_path)
    assert [line["record_id"] for line in lines] == ["q1", "q2", "q3"]
    assert all("generated_at" in line for line in lines)
    assert fake_stack.loaded_adapters == [target.final_adapter_dir]
    assert fake_stack.release_count == 2
    assert reports[0].newly_generated == 3
    assert reports[0].skipped_by_budget == 1


def test_run_dev_generation_resumes_and_skips_model_load_when_done(
    tmp_path: Path, fake_stack: FakeGenerationStack
) -> None:
    target = build_eval_target(tmp_path / "run")
    records = [build_qa_record(record_id) for record_id in ("q1", "q2")]
    run_dev_generation(build_eval_inputs([target], records[:1]))
    resumed = run_dev_generation(build_eval_inputs([target], records))
    finished = run_dev_generation(build_eval_inputs([target], records))
    assert fake_stack.generated_record_ids == ["q1", "q2"]
    assert len(fake_stack.loaded_adapters) == 2
    assert (resumed[0].already_generated, resumed[0].newly_generated) == (1, 1)
    assert (finished[0].already_generated, finished[0].newly_generated) == (2, 0)


def test_run_dev_generation_regenerates_partially_written_last_line(
    tmp_path: Path, fake_stack: FakeGenerationStack
) -> None:
    target = build_eval_target(tmp_path / "run")
    run_dev_generation(build_eval_inputs([target], [build_qa_record("q1")]))
    with target.eval_paths.generations_path.open("a", encoding="utf-8") as file:
        file.write('{"record_id": "q2", "answer')
    reports = run_dev_generation(
        build_eval_inputs([target], [build_qa_record("q1"), build_qa_record("q2")])
    )
    lines = read_jsonl_records(target.eval_paths.generations_path)
    assert reports[0].truncated_partial_line is True
    assert [line["record_id"] for line in lines] == ["q1", "q2"]


def test_run_dev_generation_records_conditions_before_first_line(
    tmp_path: Path, fake_stack: FakeGenerationStack
) -> None:
    target = build_eval_target(tmp_path / "run")
    run_dev_generation(build_eval_inputs([target], [build_qa_record("q1")]))
    recorded = json.loads(target.eval_paths.eval_conditions_path.read_text("utf-8"))
    assert recorded["generation"]["dev_file_sha256"] == "2" * 64
    assert recorded["generation"]["final_adapter_file_sha256"] == (
        target.final_adapter_file_sha256
    )
    assert recorded["judging"] is None


def test_run_dev_generation_stops_when_dev_content_changes(
    tmp_path: Path, fake_stack: FakeGenerationStack
) -> None:
    target = build_eval_target(tmp_path / "run")
    records = [build_qa_record("q1"), build_qa_record("q2")]
    run_dev_generation(build_eval_inputs([target], records[:1]))
    with pytest.raises(EvalConditionsMismatchError, match="dev_file_sha256"):
        run_dev_generation(
            build_eval_inputs([target], records, dev_file_sha256="3" * 64)
        )
    assert fake_stack.generated_record_ids == ["q1"]


def test_run_dev_generation_stops_when_adapter_file_changes(
    tmp_path: Path, fake_stack: FakeGenerationStack
) -> None:
    target = build_eval_target(tmp_path / "run")
    records = [build_qa_record("q1"), build_qa_record("q2")]
    run_dev_generation(build_eval_inputs([target], records[:1]))
    (target.final_adapter_dir / "adapter_model.safetensors").write_text(
        "retrained", encoding="utf-8"
    )
    reloaded_target = load_eval_target(target.run_dir, "dev.jsonl", SAMPLE_EVAL_DIRNAME)
    with pytest.raises(
        EvalConditionsMismatchError,
        match=r"final_adapter_file_sha256\.adapter_model\.safetensors",
    ):
        run_dev_generation(build_eval_inputs([reloaded_target], records))
    assert fake_stack.generated_record_ids == ["q1"]


def test_run_dev_generation_stops_when_generation_config_changes(
    tmp_path: Path, fake_stack: FakeGenerationStack
) -> None:
    target = build_eval_target(tmp_path / "run")
    records = [build_qa_record("q1"), build_qa_record("q2")]
    run_dev_generation(build_eval_inputs([target], records[:1]))
    changed_target = dataclasses.replace(
        target,
        generation_config={**target.generation_config, "max_new_tokens": 1024},
    )
    with pytest.raises(
        EvalConditionsMismatchError, match=r"generation_config\.max_new_tokens"
    ):
        run_dev_generation(build_eval_inputs([changed_target], records))
    assert fake_stack.generated_record_ids == ["q1"]


def test_final_adapter_dirname_matches_training_pipeline() -> None:
    assert eval_storage.FINAL_ADAPTER_DIRNAME == smoke_pipeline.FINAL_ADAPTER_DIRNAME
