import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from kant4.finetune.evaluate import eval_storage, generation_runner
from kant4.finetune.evaluate.eval_conditions import EvalConditionsMismatchError
from kant4.finetune.evaluate.eval_storage import read_jsonl_records
from kant4.finetune.evaluate.experiment_loader import (
    SUPPORTED_EVAL_QUANTIZATIONS,
    EvalQuantization,
    load_eval_target,
)
from kant4.finetune.evaluate.generation_runner import run_dev_generation
from kant4.finetune.train import (
    answer_generation,
    model_setup,
    qlora_4bit,
    smoke_pipeline,
)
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
        self.loaded_quantizations: list[EvalQuantization] = []
        self.generated_record_ids: list[str | None] = []
        self.release_count = 0
        self.skipped_record_ids = skipped_record_ids

    def load_adapter(
        self,
        settings: SftRunSettings,
        adapter_dir: Path,
        quantization: EvalQuantization,
    ) -> object:
        self.loaded_adapters.append(adapter_dir)
        self.loaded_quantizations.append(quantization)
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
        generation_runner, "load_adapter_with_training_quantization", stack.load_adapter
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
    assert recorded["generation"]["generation_config"]["quantization"] == "int8"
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


BASE_LOADER_ATTRIBUTE_NAME = "load_quantized_base_model"


def read_answer_generation_base_loader() -> object:
    return getattr(answer_generation, BASE_LOADER_ATTRIBUTE_NAME)


def patch_adapter_loading_recording_base_loaders(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[str, object]]:
    calls: list[tuple[str, object]] = []

    def load_adapter_recording_base_loader(
        settings: SftRunSettings, adapter_dir: str | Path
    ) -> object:
        calls.append((str(adapter_dir), read_answer_generation_base_loader()))
        return SimpleNamespace(model="adapter-model", tokenizer="adapter-tokenizer")

    monkeypatch.setattr(
        generation_runner,
        "load_adapter_for_inference",
        load_adapter_recording_base_loader,
    )
    return calls


@pytest.mark.parametrize(
    ("quantization", "expected_loader"),
    [
        ("int8", model_setup.load_quantized_base_model),
        ("nf4", qlora_4bit.load_nf4_base_model),
    ],
)
def test_run_dev_generation_loads_base_model_with_training_quantization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    quantization: str,
    expected_loader: object,
) -> None:
    calls = patch_adapter_loading_recording_base_loaders(monkeypatch)
    received_models: list[tuple[object, object]] = []

    def generate_with_loaded_model(
        model: object, tokenizer: object, record: QaRecord, settings: object
    ) -> GenerationResult:
        received_models.append((model, tokenizer))
        return FakeGenerationStack().generate(model, tokenizer, record, settings)

    monkeypatch.setattr(
        generation_runner, "generate_answer", generate_with_loaded_model
    )
    monkeypatch.setattr(generation_runner, "release_gpu_memory", lambda: None)
    target = build_eval_target(tmp_path / "run", quantization)
    run_dev_generation(build_eval_inputs([target], [build_qa_record("q1")]))
    assert calls == [(str(target.final_adapter_dir), expected_loader)]
    assert received_models == [("adapter-model", "adapter-tokenizer")]
    assert read_answer_generation_base_loader() is model_setup.load_quantized_base_model


def test_supported_eval_quantizations_include_nf4_training_label() -> None:
    assert qlora_4bit.QUANTIZATION_TYPE_4BIT in SUPPORTED_EVAL_QUANTIZATIONS


def test_run_dev_generation_stops_when_quantization_changes(
    tmp_path: Path, fake_stack: FakeGenerationStack
) -> None:
    target = build_eval_target(tmp_path / "run")
    records = [build_qa_record("q1"), build_qa_record("q2")]
    run_dev_generation(build_eval_inputs([target], records[:1]))
    nf4_target = dataclasses.replace(
        target, generation_config={**target.generation_config, "quantization": "nf4"}
    )
    with pytest.raises(
        EvalConditionsMismatchError,
        match=r"generation_config\.quantization: 기록 'int8' / 지금 'nf4'",
    ):
        run_dev_generation(build_eval_inputs([nf4_target], records))
    assert fake_stack.loaded_quantizations == ["int8"]


def test_run_dev_generation_stops_on_results_recorded_without_quantization(
    tmp_path: Path, fake_stack: FakeGenerationStack
) -> None:
    target = build_eval_target(tmp_path / "run")
    records = [build_qa_record("q1"), build_qa_record("q2")]
    run_dev_generation(build_eval_inputs([target], records[:1]))
    conditions_path = target.eval_paths.eval_conditions_path
    recorded = json.loads(conditions_path.read_text("utf-8"))
    del recorded["generation"]["generation_config"]["quantization"]
    conditions_path.write_text(json.dumps(recorded), encoding="utf-8")
    with pytest.raises(
        EvalConditionsMismatchError,
        match=r"generation_config\.quantization: 기록 없음 / 지금 'int8'",
    ):
        run_dev_generation(build_eval_inputs([target], records))
    assert fake_stack.generated_record_ids == ["q1"]
