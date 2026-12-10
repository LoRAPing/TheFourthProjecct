import dataclasses
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from kant4.finetune.evaluate import eval_storage, generation_runner
from kant4.finetune.evaluate.base_target import (
    BaseModelEvalSettings,
    build_base_eval_target,
)
from kant4.finetune.evaluate.eval_conditions import EvalConditionsMismatchError
from kant4.finetune.evaluate.eval_storage import read_jsonl_records
from kant4.finetune.evaluate.experiment_loader import (
    SUPPORTED_EVAL_QUANTIZATIONS,
    EvalQuantization,
    EvalTarget,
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
from kant4.finetune.train.chat_tokenization import render_inference_prompt
from kant4.finetune.train.jsonl_source import JsonObject, QaRecord
from kant4.finetune.train.settings import SftRunSettings
from tests.finetune.evaluate.run_dir_builders import (
    SAMPLE_EVAL_DIRNAME,
    SAMPLE_TRAINING_MAX_TOTAL_TOKENS,
    build_eval_inputs,
    build_eval_target,
    build_promptable_qa_record,
    rewrite_include_over_limit_samples,
)
from tests.finetune.train.fakes import (
    CHARACTER_ID_OFFSET,
    SPECIAL_TOKEN_IDS,
    FakeQwenTokenizer,
)

SAMPLE_MAX_NEW_TOKENS = 512
LONG_CONTEXT = "가" * 5000
GENERATED_TEXT_TOKEN_ID = CHARACTER_ID_OFFSET + ord("a")
END_OF_TURN_TOKEN_ID = SPECIAL_TOKEN_IDS["<|im_end|>"]


def build_short_record(record_id: str) -> QaRecord:
    return build_promptable_qa_record(record_id)


def build_long_record(record_id: str) -> QaRecord:
    return build_promptable_qa_record(record_id, LONG_CONTEXT)


def measure_fake_prompt_length(record: QaRecord) -> int:
    return len(render_inference_prompt(FakeQwenTokenizer(), record, False).token_ids)


def read_recorded_generation_config(target: EvalTarget) -> JsonObject:
    recorded = json.loads(target.eval_paths.eval_conditions_path.read_text("utf-8"))
    generation_config: JsonObject = recorded["generation"]["generation_config"]
    return generation_config


class FakeGenerationStack:
    def __init__(self, skipped_record_ids: frozenset[str] = frozenset()) -> None:
        self.loaded_adapters: list[Path] = []
        self.loaded_quantizations: list[EvalQuantization] = []
        self.generated_record_ids: list[str | None] = []
        self.generation_max_total_tokens: list[int] = []
        self.load_max_total_tokens: list[int] = []
        self.load_events: list[tuple[str, Path]] = []
        self.conditions_recorded_before_load: list[bool] = []
        self.release_count = 0
        self.skipped_record_ids = skipped_record_ids

    def load_tokenizer(self, adapter_dir: Path) -> FakeQwenTokenizer:
        self.load_events.append(("tokenizer", adapter_dir))
        return FakeQwenTokenizer()

    def load_adapter(
        self,
        settings: SftRunSettings,
        adapter_dir: Path,
        quantization: EvalQuantization,
    ) -> object:
        self.load_events.append(("model", adapter_dir))
        conditions_path = (
            adapter_dir.parent / SAMPLE_EVAL_DIRNAME / "eval_conditions.json"
        )
        self.conditions_recorded_before_load.append(conditions_path.is_file())
        self.loaded_adapters.append(adapter_dir)
        self.loaded_quantizations.append(quantization)
        self.load_max_total_tokens.append(settings.max_total_tokens)
        return SimpleNamespace(model="model", tokenizer="tokenizer")

    def generate(
        self,
        model: object,
        tokenizer: object,
        record: QaRecord,
        settings: SftRunSettings,
    ) -> GenerationResult:
        self.generated_record_ids.append(record.record_id)
        self.generation_max_total_tokens.append(settings.max_total_tokens)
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
        generation_runner, "load_adapter_tokenizer", stack.load_tokenizer
    )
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
    records = [build_short_record(record_id) for record_id in ("q1", "q2", "q3")]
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
    records = [build_short_record(record_id) for record_id in ("q1", "q2")]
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
    run_dev_generation(build_eval_inputs([target], [build_short_record("q1")]))
    with target.eval_paths.generations_path.open("a", encoding="utf-8") as file:
        file.write('{"record_id": "q2", "answer')
    reports = run_dev_generation(
        build_eval_inputs(
            [target], [build_short_record("q1"), build_short_record("q2")]
        )
    )
    lines = read_jsonl_records(target.eval_paths.generations_path)
    assert reports[0].truncated_partial_line is True
    assert [line["record_id"] for line in lines] == ["q1", "q2"]


def test_run_dev_generation_records_conditions_before_first_line(
    tmp_path: Path, fake_stack: FakeGenerationStack
) -> None:
    target = build_eval_target(tmp_path / "run")
    run_dev_generation(build_eval_inputs([target], [build_short_record("q1")]))
    recorded = json.loads(target.eval_paths.eval_conditions_path.read_text("utf-8"))
    assert recorded["generation"]["dev_file_sha256"] == "2" * 64
    assert recorded["generation"]["final_adapter_file_sha256"] == (
        target.final_adapter_file_sha256
    )
    assert recorded["generation"]["generation_config"]["quantization"] == "int8"
    assert recorded["judging"] is None


def test_run_dev_generation_sizes_eval_length_to_longest_dev_prompt(
    tmp_path: Path, fake_stack: FakeGenerationStack
) -> None:
    target = build_eval_target(tmp_path / "run")
    records = [build_short_record("q1"), build_long_record("q2")]
    longest_prompt_length = measure_fake_prompt_length(records[1])
    expected_eval_length = longest_prompt_length + SAMPLE_MAX_NEW_TOKENS
    reports = run_dev_generation(build_eval_inputs([target], records))
    generation_config = read_recorded_generation_config(target)
    assert longest_prompt_length > SAMPLE_TRAINING_MAX_TOTAL_TOKENS
    assert generation_config["include_over_limit_samples"] is True
    assert generation_config["training_max_total_tokens"] == (
        SAMPLE_TRAINING_MAX_TOTAL_TOKENS
    )
    assert generation_config["eval_length"] == {
        "eval_max_total_tokens": expected_eval_length,
        "dev_longest_prompt_length": longest_prompt_length,
    }
    assert fake_stack.load_max_total_tokens == [expected_eval_length]
    assert fake_stack.generation_max_total_tokens == [expected_eval_length] * 2
    assert reports[0].eval_max_total_tokens == expected_eval_length


def test_run_dev_generation_keeps_training_length_when_longest_prompt_fits(
    tmp_path: Path, fake_stack: FakeGenerationStack
) -> None:
    target = build_eval_target(tmp_path / "run")
    record = build_short_record("q1")
    run_dev_generation(build_eval_inputs([target], [record]))
    generation_config = read_recorded_generation_config(target)
    assert generation_config["eval_length"] == {
        "eval_max_total_tokens": SAMPLE_TRAINING_MAX_TOTAL_TOKENS,
        "dev_longest_prompt_length": measure_fake_prompt_length(record),
    }
    assert fake_stack.load_max_total_tokens == [SAMPLE_TRAINING_MAX_TOTAL_TOKENS]


def test_run_dev_generation_measures_whole_dev_regardless_of_max_eval_rows(
    tmp_path: Path, fake_stack: FakeGenerationStack
) -> None:
    target = build_eval_target(tmp_path / "run")
    dev_records = [build_short_record("q1"), build_long_record("q2")]
    expected_eval_length = (
        measure_fake_prompt_length(dev_records[1]) + SAMPLE_MAX_NEW_TOKENS
    )
    trial_inputs = build_eval_inputs([target], dev_records[:1])
    run_dev_generation(
        dataclasses.replace(
            trial_inputs,
            dev_dataset=dataclasses.replace(
                trial_inputs.dev_dataset, records=dev_records
            ),
        )
    )
    trial_generation_config = read_recorded_generation_config(target)
    run_dev_generation(build_eval_inputs([target], dev_records))
    assert trial_generation_config["eval_length"] == {
        "eval_max_total_tokens": expected_eval_length,
        "dev_longest_prompt_length": measure_fake_prompt_length(dev_records[1]),
    }
    assert read_recorded_generation_config(target) == trial_generation_config
    assert fake_stack.load_max_total_tokens == [expected_eval_length] * 2
    assert fake_stack.generated_record_ids == ["q1", "q2"]


def test_run_dev_generation_uses_training_length_when_training_excluded_long_rows(
    tmp_path: Path, fake_stack: FakeGenerationStack
) -> None:
    target = build_eval_target(tmp_path / "run", include_over_limit_samples=False)
    records = [build_short_record("q1"), build_long_record("q2")]
    run_dev_generation(build_eval_inputs([target], records))
    generation_config = read_recorded_generation_config(target)
    assert generation_config["include_over_limit_samples"] is False
    assert generation_config["eval_length"] == {
        "eval_max_total_tokens": SAMPLE_TRAINING_MAX_TOTAL_TOKENS,
        "dev_longest_prompt_length": measure_fake_prompt_length(records[1]),
    }
    assert fake_stack.load_max_total_tokens == [SAMPLE_TRAINING_MAX_TOTAL_TOKENS]


def test_run_dev_generation_follows_default_policy_when_not_recorded(
    tmp_path: Path, fake_stack: FakeGenerationStack
) -> None:
    target = build_eval_target(tmp_path / "run", include_over_limit_samples=None)
    records = [build_short_record("q1"), build_long_record("q2")]
    run_dev_generation(build_eval_inputs([target], records))
    generation_config = read_recorded_generation_config(target)
    defaulted_keys = generation_config["defaulted_keys"]
    eval_length = generation_config["eval_length"]
    assert generation_config["include_over_limit_samples"] is True
    assert isinstance(defaulted_keys, list)
    assert "include_over_limit_samples" in defaulted_keys
    assert isinstance(eval_length, dict)
    assert eval_length["eval_max_total_tokens"] == (
        measure_fake_prompt_length(records[1]) + SAMPLE_MAX_NEW_TOKENS
    )


def test_run_dev_generation_measures_and_confirms_all_targets_before_loading_models(
    tmp_path: Path, fake_stack: FakeGenerationStack
) -> None:
    first_target = build_eval_target(tmp_path / "first")
    second_target = build_eval_target(tmp_path / "second")
    run_dev_generation(
        build_eval_inputs([first_target, second_target], [build_short_record("q1")])
    )
    assert fake_stack.load_events == [
        ("tokenizer", first_target.final_adapter_dir),
        ("tokenizer", second_target.final_adapter_dir),
        ("model", first_target.final_adapter_dir),
        ("model", second_target.final_adapter_dir),
    ]
    assert fake_stack.conditions_recorded_before_load == [True, True]


def test_run_dev_generation_stops_before_model_load_when_length_policy_changes(
    tmp_path: Path, fake_stack: FakeGenerationStack
) -> None:
    target = build_eval_target(tmp_path / "run")
    records = [build_short_record("q1"), build_short_record("q2")]
    run_dev_generation(build_eval_inputs([target], records[:1]))
    rewrite_include_over_limit_samples(target.run_dir, False)
    changed_target = load_eval_target(target.run_dir, "dev.jsonl", SAMPLE_EVAL_DIRNAME)
    with pytest.raises(
        EvalConditionsMismatchError,
        match=r"generation_config\.include_over_limit_samples: 기록 True / 지금 False",
    ):
        run_dev_generation(build_eval_inputs([changed_target], records))
    assert fake_stack.generated_record_ids == ["q1"]
    assert fake_stack.loaded_adapters == [target.final_adapter_dir]


def test_run_dev_generation_stops_when_dev_content_changes(
    tmp_path: Path, fake_stack: FakeGenerationStack
) -> None:
    target = build_eval_target(tmp_path / "run")
    records = [build_short_record("q1"), build_short_record("q2")]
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
    records = [build_short_record("q1"), build_short_record("q2")]
    run_dev_generation(build_eval_inputs([target], records[:1]))
    (target.run_dir / "final_adapter" / "adapter_model.safetensors").write_text(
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
    records = [build_short_record("q1"), build_short_record("q2")]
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


class FakeGenerationTokenizer(FakeQwenTokenizer):
    eos_token_id = None
    pad_token_id = None

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        special_token_ids = set(SPECIAL_TOKEN_IDS.values())
        kept_token_ids = [
            token_id
            for token_id in token_ids
            if not (skip_special_tokens and token_id in special_token_ids)
        ]
        return super().decode(kept_token_ids)


class FakeTokenModel:
    def __init__(self) -> None:
        self.received_max_new_tokens: list[object] = []

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def generate(
        self, *, input_ids: torch.Tensor, **generation_options: object
    ) -> torch.Tensor:
        self.received_max_new_tokens.append(generation_options["max_new_tokens"])
        new_token_ids = torch.tensor([[GENERATED_TEXT_TOKEN_ID, END_OF_TURN_TOKEN_ID]])
        return torch.cat([input_ids, new_token_ids], dim=1)


def run_generation_with_real_budget(
    monkeypatch: pytest.MonkeyPatch, target: EvalTarget, records: list[QaRecord]
) -> FakeTokenModel:
    token_model = FakeTokenModel()

    def load_fake_tokenizer(adapter_dir: Path) -> FakeGenerationTokenizer:
        return FakeGenerationTokenizer()

    def load_fake_inference_model(
        settings: SftRunSettings, adapter_dir: Path, quantization: EvalQuantization
    ) -> object:
        return SimpleNamespace(model=token_model, tokenizer=FakeGenerationTokenizer())

    monkeypatch.setattr(
        generation_runner, "load_adapter_tokenizer", load_fake_tokenizer
    )
    monkeypatch.setattr(
        generation_runner,
        "load_adapter_with_training_quantization",
        load_fake_inference_model,
    )
    monkeypatch.setattr(generation_runner, "release_gpu_memory", lambda: None)
    run_dev_generation(build_eval_inputs([target], records))
    return token_model


def test_run_dev_generation_gives_full_answer_budget_to_rows_over_training_length(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = build_eval_target(tmp_path / "run")
    records = [build_short_record("q1"), build_long_record("q2")]
    token_model = run_generation_with_real_budget(monkeypatch, target, records)
    lines = read_jsonl_records(target.eval_paths.generations_path)
    assert [line["skip_reason"] for line in lines] == [None, None]
    assert [line["max_new_tokens"] for line in lines] == [SAMPLE_MAX_NEW_TOKENS] * 2
    assert lines[1]["prompt_length"] == measure_fake_prompt_length(records[1])
    assert measure_fake_prompt_length(records[1]) > SAMPLE_TRAINING_MAX_TOTAL_TOKENS
    assert token_model.received_max_new_tokens == [SAMPLE_MAX_NEW_TOKENS] * 2


def test_run_dev_generation_skips_rows_over_training_length_under_hard_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = build_eval_target(tmp_path / "run", include_over_limit_samples=False)
    records = [build_short_record("q1"), build_long_record("q2")]
    token_model = run_generation_with_real_budget(monkeypatch, target, records)
    lines = read_jsonl_records(target.eval_paths.generations_path)
    long_row_skip_reason = lines[1]["skip_reason"]
    assert lines[0]["skip_reason"] is None
    assert lines[0]["max_new_tokens"] == SAMPLE_MAX_NEW_TOKENS
    assert isinstance(long_row_skip_reason, str)
    assert f"상한 {SAMPLE_TRAINING_MAX_TOTAL_TOKENS}" in long_row_skip_reason
    assert token_model.received_max_new_tokens == [SAMPLE_MAX_NEW_TOKENS]


def test_load_adapter_tokenizer_reads_final_adapter_dir_like_inference_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    received_sources: list[object] = []
    adapter_tokenizer = FakeQwenTokenizer()

    def record_tokenizer_source(source: object) -> FakeQwenTokenizer:
        received_sources.append(source)
        return adapter_tokenizer

    monkeypatch.setattr(
        generation_runner,
        "AutoTokenizer",
        SimpleNamespace(from_pretrained=record_tokenizer_source),
    )
    adapter_dir = tmp_path / "run" / "final_adapter"
    loaded_tokenizer: object = generation_runner.load_adapter_tokenizer(adapter_dir)
    assert loaded_tokenizer is adapter_tokenizer
    assert received_sources == [str(adapter_dir)]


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

    def load_fake_tokenizer(adapter_dir: Path) -> FakeQwenTokenizer:
        return FakeQwenTokenizer()

    monkeypatch.setattr(
        generation_runner,
        "load_adapter_for_inference",
        load_adapter_recording_base_loader,
    )
    monkeypatch.setattr(
        generation_runner, "load_adapter_tokenizer", load_fake_tokenizer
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
        model: object, tokenizer: object, record: QaRecord, settings: SftRunSettings
    ) -> GenerationResult:
        received_models.append((model, tokenizer))
        return FakeGenerationStack().generate(model, tokenizer, record, settings)

    monkeypatch.setattr(
        generation_runner, "generate_answer", generate_with_loaded_model
    )
    monkeypatch.setattr(generation_runner, "release_gpu_memory", lambda: None)
    target = build_eval_target(tmp_path / "run", quantization)
    run_dev_generation(build_eval_inputs([target], [build_short_record("q1")]))
    assert calls == [(str(target.final_adapter_dir), expected_loader)]
    assert received_models == [("adapter-model", "adapter-tokenizer")]
    assert read_answer_generation_base_loader() is model_setup.load_quantized_base_model


class BaseModelLoadReachedError(RuntimeError):
    pass


def install_fake_unsloth_recording_load_length(
    monkeypatch: pytest.MonkeyPatch,
) -> list[object]:
    loaded_lengths: list[object] = []

    def record_load_length_and_stop(**load_arguments: object) -> object:
        loaded_lengths.append(load_arguments["max_seq_length"])
        raise BaseModelLoadReachedError

    def accept_sequence_length(settings: SftRunSettings, max_seq_length: int) -> None:
        return None

    def skip_hub_timeout(timeout_seconds: float) -> None:
        return None

    unsloth_module = ModuleType("unsloth")
    monkeypatch.setattr(
        unsloth_module,
        "FastLanguageModel",
        SimpleNamespace(from_pretrained=record_load_length_and_stop),
        raising=False,
    )
    monkeypatch.setitem(sys.modules, "unsloth", unsloth_module)
    for loader_module in (model_setup, qlora_4bit):
        monkeypatch.setattr(loader_module, "configure_hub_timeout", skip_hub_timeout)
        monkeypatch.setattr(
            loader_module, "reject_unsupported_sequence_length", accept_sequence_length
        )
    return loaded_lengths


@pytest.mark.parametrize("quantization", ["int8", "nf4"])
def test_run_dev_generation_loads_base_model_with_eval_length(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quantization: str
) -> None:
    loaded_lengths = install_fake_unsloth_recording_load_length(monkeypatch)

    def load_fake_tokenizer(adapter_dir: Path) -> FakeQwenTokenizer:
        return FakeQwenTokenizer()

    monkeypatch.setattr(
        generation_runner, "load_adapter_tokenizer", load_fake_tokenizer
    )
    monkeypatch.setattr(generation_runner, "release_gpu_memory", lambda: None)
    target = build_eval_target(tmp_path / "run", quantization)
    records = [build_short_record("q1"), build_long_record("q2")]
    with pytest.raises(BaseModelLoadReachedError):
        run_dev_generation(build_eval_inputs([target], records))
    assert loaded_lengths == [
        measure_fake_prompt_length(records[1]) + SAMPLE_MAX_NEW_TOKENS
    ]


def test_supported_eval_quantizations_include_nf4_training_label() -> None:
    assert qlora_4bit.QUANTIZATION_TYPE_4BIT in SUPPORTED_EVAL_QUANTIZATIONS


def test_run_dev_generation_stops_when_quantization_changes(
    tmp_path: Path, fake_stack: FakeGenerationStack
) -> None:
    target = build_eval_target(tmp_path / "run")
    records = [build_short_record("q1"), build_short_record("q2")]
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
    records = [build_short_record("q1"), build_short_record("q2")]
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


def build_base_target(
    base_output_dir: Path, quantization: EvalQuantization
) -> EvalTarget:
    settings = BaseModelEvalSettings(
        dev_path="dev.jsonl",
        base_quantization=quantization,
        base_output_dir=str(base_output_dir),
    )
    return build_base_eval_target(settings, quantization)


class FakeBaseLoadingStack:
    def __init__(self) -> None:
        self.tokenizer_settings: list[SftRunSettings] = []
        self.base_loads: list[tuple[int, object]] = []
        self.adapter_loads: list[object] = []

    def load_approved_tokenizer(self, settings: SftRunSettings) -> FakeQwenTokenizer:
        self.tokenizer_settings.append(settings)
        return FakeQwenTokenizer()

    def load_base(self, settings: SftRunSettings) -> object:
        self.base_loads.append(
            (settings.max_total_tokens, read_answer_generation_base_loader())
        )
        return SimpleNamespace(model="base-model", tokenizer="base-tokenizer")

    def load_adapter(self, settings: SftRunSettings, adapter_dir: Path) -> object:
        self.adapter_loads.append(adapter_dir)
        return SimpleNamespace(model="adapter-model", tokenizer="adapter-tokenizer")


@pytest.fixture
def fake_base_stack(monkeypatch: pytest.MonkeyPatch) -> FakeBaseLoadingStack:
    stack = FakeBaseLoadingStack()
    monkeypatch.setattr(
        generation_runner, "load_approved_tokenizer", stack.load_approved_tokenizer
    )
    monkeypatch.setattr(generation_runner, "load_base_for_inference", stack.load_base)
    monkeypatch.setattr(
        generation_runner, "load_adapter_for_inference", stack.load_adapter
    )
    monkeypatch.setattr(
        generation_runner, "generate_answer", FakeGenerationStack().generate
    )
    monkeypatch.setattr(generation_runner, "release_gpu_memory", lambda: None)
    return stack


@pytest.mark.parametrize(
    ("quantization", "expected_loader"),
    [
        ("int8", model_setup.load_quantized_base_model),
        ("nf4", qlora_4bit.load_nf4_base_model),
    ],
)
def test_run_dev_generation_loads_base_model_without_adapter_for_base_target(
    tmp_path: Path,
    fake_base_stack: FakeBaseLoadingStack,
    quantization: EvalQuantization,
    expected_loader: object,
) -> None:
    target = build_base_target(tmp_path / "base", quantization)
    records = [build_short_record("q1"), build_long_record("q2")]
    expected_eval_length = (
        measure_fake_prompt_length(records[1]) + SAMPLE_MAX_NEW_TOKENS
    )
    reports = run_dev_generation(build_eval_inputs([target], records))
    lines = read_jsonl_records(target.eval_paths.generations_path)
    assert fake_base_stack.base_loads == [(expected_eval_length, expected_loader)]
    assert fake_base_stack.adapter_loads == []
    assert fake_base_stack.tokenizer_settings == [target.generation_settings]
    assert [line["record_id"] for line in lines] == ["q1", "q2"]
    assert reports[0].run_dir == str(tmp_path / "base" / f"base-{quantization}")
    assert read_answer_generation_base_loader() is model_setup.load_quantized_base_model


def test_run_dev_generation_records_base_conditions_without_adapter_hashes(
    tmp_path: Path, fake_base_stack: FakeBaseLoadingStack
) -> None:
    target = build_base_target(tmp_path / "base", "nf4")
    run_dev_generation(build_eval_inputs([target], [build_short_record("q1")]))
    recorded = json.loads(target.eval_paths.eval_conditions_path.read_text("utf-8"))
    generation_config = recorded["generation"]["generation_config"]
    assert recorded["generation"]["final_adapter_file_sha256"] == {}
    assert generation_config["evaluated_model"] == "base"
    assert generation_config["quantization"] == "nf4"


def test_run_dev_generation_evaluates_both_base_quantizations_in_order(
    tmp_path: Path, fake_base_stack: FakeBaseLoadingStack
) -> None:
    targets = [
        build_base_target(tmp_path / "base", quantization)
        for quantization in ("nf4", "int8")
    ]
    run_dev_generation(build_eval_inputs(targets, [build_short_record("q1")]))
    assert [loader for _, loader in fake_base_stack.base_loads] == [
        qlora_4bit.load_nf4_base_model,
        model_setup.load_quantized_base_model,
    ]
    assert all(target.eval_paths.generations_path.is_file() for target in targets)
