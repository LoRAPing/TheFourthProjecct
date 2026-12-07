import dataclasses
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import cast

import pytest
import torch
from transformers import PreTrainedTokenizerBase, PreTrainedTokenizerFast

from kant4.finetune.train import (
    answer_generation,
    model_setup,
    optimizer_comparison,
    qlora_4bit,
    smoke_pipeline,
)
from kant4.finetune.train.manifests import (
    ResumeMismatchError,
    read_run_manifest,
    validate_resume_inputs,
)
from kant4.finetune.train.model_setup import (
    TrainableParameterReport,
    TrainingSession,
    WeightIdentity,
)
from kant4.finetune.train.optimizer_comparison import OptimizerComparison
from kant4.finetune.train.qlora_4bit import (
    Nf4QuantizationReport,
    build_nf4_actual_config,
    build_nf4_profile_run_label,
    describe_nf4_quantization,
    is_nf4_bf16_report,
    record_nf4_loaded_model,
    resume_nf4_run,
    run_nf4_optimizer_comparison,
    use_nf4_loading_path,
)
from kant4.finetune.train.session_check import PeakVramReading, SessionReport
from kant4.finetune.train.settings import (
    SftRunSettings,
    TrainProfile,
    build_train_profile,
)
from kant4.finetune.train.sft_training import REQUIRED_CHECKPOINT_FILES
from kant4.finetune.train.smoke_pipeline import (
    PreparedData,
    RunPaths,
    prepare_training_data,
    start_run,
)
from tests.finetune.train.fakes import FakeQwenTokenizer

NF4_BF16_REPORT = Nf4QuantizationReport(
    load_in_8bit=False,
    load_in_4bit=True,
    linear_8bit_module_count=0,
    int8_weight_module_count=0,
    quant_type="nf4",
    compute_dtype="bfloat16",
    double_quant=True,
    linear_4bit_module_count=2,
    nf4_weight_module_count=2,
)
REPLACED_ATTRIBUTES = (
    (model_setup, "load_quantized_base_model"),
    (answer_generation, "load_quantized_base_model"),
    (smoke_pipeline, "build_actual_config"),
    (smoke_pipeline, "TRAINING_METHOD"),
    (smoke_pipeline, "record_loaded_model"),
    (smoke_pipeline, "build_profile_run_label"),
    (optimizer_comparison, "build_actual_config"),
    (optimizer_comparison, "record_loaded_model"),
    (optimizer_comparison, "build_profile_run_label"),
)
ORIGINAL_ATTRIBUTE_VALUES = [
    getattr(module, attribute_name) for module, attribute_name in REPLACED_ATTRIBUTES
]
NF4_ATTRIBUTE_VALUES = (
    qlora_4bit.load_nf4_base_model,
    qlora_4bit.load_nf4_base_model,
    build_nf4_actual_config,
    "4bit QLoRA SFT",
    record_nf4_loaded_model,
    build_nf4_profile_run_label,
    build_nf4_actual_config,
    record_nf4_loaded_model,
    build_nf4_profile_run_label,
)
FIXED_PEAK_VRAM = PeakVramReading(
    peak_reserved_gib=21.5, peak_allocated_gib=20.0, basis="fixed"
)


class Linear4bit(torch.nn.Module):
    def __init__(self, quant_type: str | None) -> None:
        super().__init__()
        self.weight = SimpleNamespace(
            quant_state=SimpleNamespace(quant_type=quant_type)
        )


@dataclass
class FakeQuantizedModel:
    config: object
    layers: list[torch.nn.Module] = field(default_factory=list[torch.nn.Module])

    def modules(self) -> Iterator[torch.nn.Module]:
        return iter(self.layers)


@pytest.fixture
def prepared(
    smoke_settings: SftRunSettings, fake_tokenizer: FakeQwenTokenizer
) -> PreparedData:
    return prepare_training_data(smoke_settings, fake_tokenizer)


def read_current_attribute_values() -> list[object]:
    return [
        getattr(module, attribute_name)
        for module, attribute_name in REPLACED_ATTRIBUTES
    ]


def test_use_nf4_loading_path_swaps_nine_attributes_and_restores_them() -> None:
    with use_nf4_loading_path():
        assert read_current_attribute_values() == list(NF4_ATTRIBUTE_VALUES)

    assert read_current_attribute_values() == ORIGINAL_ATTRIBUTE_VALUES


def test_use_nf4_loading_path_restores_attributes_after_error() -> None:
    with pytest.raises(KeyError), use_nf4_loading_path():
        raise KeyError("boom")

    assert read_current_attribute_values() == ORIGINAL_ATTRIBUTE_VALUES


def test_run_nf4_optimizer_comparison_runs_comparison_inside_nf4_path(
    monkeypatch: pytest.MonkeyPatch,
    smoke_settings: SftRunSettings,
    prepared: PreparedData,
    session_report_stub: SessionReport,
    tiny_chat_tokenizer: PreTrainedTokenizerFast,
) -> None:
    observed_attribute_values: list[list[object]] = []
    fake_comparison = cast(OptimizerComparison, {"experiments": []})

    def record_comparison_call(*comparison_arguments: object) -> OptimizerComparison:
        observed_attribute_values.append(read_current_attribute_values())
        return fake_comparison

    monkeypatch.setattr(qlora_4bit, "run_optimizer_comparison", record_comparison_call)

    comparison = run_nf4_optimizer_comparison(
        smoke_settings, tiny_chat_tokenizer, prepared, session_report_stub, None
    )

    assert comparison is fake_comparison
    assert observed_attribute_values == [list(NF4_ATTRIBUTE_VALUES)]
    assert read_current_attribute_values() == ORIGINAL_ATTRIBUTE_VALUES


def test_build_nf4_actual_config_marks_quantization_nf4(
    sft_settings: SftRunSettings,
) -> None:
    actual_config = build_nf4_actual_config(
        sft_settings, build_train_profile(sft_settings), 4096
    )

    assert actual_config["quantization"] == "nf4"


def test_build_nf4_profile_run_label_prefixes_nf4() -> None:
    assert build_nf4_profile_run_label(TrainProfile(2, 8, 64, 64)) == "nf4-b2x8-r64"


@pytest.mark.parametrize(
    ("report_changes", "expected"),
    [
        ({}, True),
        ({"load_in_8bit": True, "load_in_4bit": False}, False),
        ({"quant_type": "fp4"}, False),
        ({"compute_dtype": "float16"}, False),
        ({"nf4_weight_module_count": 1}, False),
        ({"linear_4bit_module_count": 0, "nf4_weight_module_count": 0}, False),
    ],
)
def test_is_nf4_bf16_report_accepts_only_nf4_with_bf16_compute(
    report_changes: dict[str, object], expected: bool
) -> None:
    report = cast(Nf4QuantizationReport, {**NF4_BF16_REPORT, **report_changes})

    assert is_nf4_bf16_report(report) is expected


def test_describe_nf4_quantization_counts_linear4bit_and_nf4_weights() -> None:
    quantized_model = FakeQuantizedModel(
        config=SimpleNamespace(
            quantization_config={
                "load_in_4bit": True,
                "load_in_8bit": False,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_compute_dtype": torch.bfloat16,
                "bnb_4bit_use_double_quant": True,
            }
        ),
        layers=[Linear4bit("nf4"), Linear4bit("fp4"), torch.nn.Linear(2, 2)],
    )

    report = describe_nf4_quantization(quantized_model)

    assert report["compute_dtype"] == "bfloat16"
    assert (report["quant_type"], report["double_quant"]) == ("nf4", True)
    assert (report["linear_4bit_module_count"], report["nf4_weight_module_count"]) == (
        2,
        1,
    )
    assert is_nf4_bf16_report(report) is False


NF4_BF16_QUANTIZATION_CONFIG = {
    "load_in_4bit": True,
    "load_in_8bit": False,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_compute_dtype": "bfloat16",
    "bnb_4bit_use_double_quant": True,
}


def install_fake_unsloth_loader(
    monkeypatch: pytest.MonkeyPatch, loaded_model: FakeQuantizedModel
) -> list[dict[str, object]]:
    load_calls: list[dict[str, object]] = []

    def load_fake_model(
        **load_arguments: object,
    ) -> tuple[FakeQuantizedModel, str]:
        load_calls.append(load_arguments)
        return loaded_model, "loader-tokenizer"

    unsloth_module = ModuleType("unsloth")
    monkeypatch.setattr(
        unsloth_module,
        "FastLanguageModel",
        SimpleNamespace(from_pretrained=load_fake_model),
        raising=False,
    )
    monkeypatch.setitem(sys.modules, "unsloth", unsloth_module)
    hub_timeouts: list[float] = []
    checked_lengths: list[int] = []

    def accept_sequence_length(settings: SftRunSettings, max_seq_length: int) -> None:
        checked_lengths.append(max_seq_length)

    monkeypatch.setattr(qlora_4bit, "configure_hub_timeout", hub_timeouts.append)
    monkeypatch.setattr(
        qlora_4bit, "reject_unsupported_sequence_length", accept_sequence_length
    )
    return load_calls


def test_load_nf4_base_model_loads_in_4bit_with_bf16_compute(
    monkeypatch: pytest.MonkeyPatch, sft_settings: SftRunSettings
) -> None:
    load_calls = install_fake_unsloth_loader(
        monkeypatch,
        FakeQuantizedModel(
            config=SimpleNamespace(
                _name_or_path="unsloth/Qwen3-14B",
                _commit_hash="c" * 40,
                quantization_config=NF4_BF16_QUANTIZATION_CONFIG,
            ),
            layers=[Linear4bit("nf4"), Linear4bit("nf4")],
        ),
    )

    loaded_base_model = qlora_4bit.load_nf4_base_model(sft_settings, 4096)

    assert load_calls[0]["load_in_4bit"] is True
    assert load_calls[0]["load_in_8bit"] is False
    assert load_calls[0]["dtype"] == torch.bfloat16
    assert load_calls[0]["use_exact_model_name"] is True
    assert loaded_base_model.quantization_report == NF4_BF16_REPORT
    assert loaded_base_model.weight_identity == WeightIdentity(
        "unsloth/Qwen3-14B", "c" * 40
    )


def test_load_nf4_base_model_rejects_model_without_nf4_weights(
    monkeypatch: pytest.MonkeyPatch, sft_settings: SftRunSettings
) -> None:
    install_fake_unsloth_loader(
        monkeypatch,
        FakeQuantizedModel(
            config=SimpleNamespace(quantization_config=NF4_BF16_QUANTIZATION_CONFIG),
            layers=[Linear4bit("fp4")],
        ),
    )

    with pytest.raises(ValueError, match="4bit NF4"):
        qlora_4bit.load_nf4_base_model(sft_settings, 4096)


def start_smoke_run(
    settings: SftRunSettings, prepared: PreparedData, environment: SessionReport
) -> RunPaths:
    return start_run(settings, prepared, build_train_profile(settings), environment)


def test_validate_resume_inputs_rejects_int8_run_with_nf4_config(
    smoke_settings: SftRunSettings,
    prepared: PreparedData,
    session_report_stub: SessionReport,
) -> None:
    run_paths = start_smoke_run(smoke_settings, prepared, session_report_stub)

    with pytest.raises(ResumeMismatchError, match="양자화"):
        validate_resume_inputs(
            run_paths.run_dir,
            prepared.dataset_manifest,
            prepared.selected_row_numbers,
            build_nf4_actual_config(
                smoke_settings,
                build_train_profile(smoke_settings),
                prepared.training_max_length,
            ),
        )


def test_record_nf4_loaded_model_records_4bit_frozen_check(
    smoke_settings: SftRunSettings,
    prepared: PreparedData,
    session_report_stub: SessionReport,
) -> None:
    run_paths = start_smoke_run(smoke_settings, prepared, session_report_stub)
    loaded_session = TrainingSession(
        model=None,
        weight_identity=WeightIdentity("unsloth/Qwen3-14B", "a" * 40),
        quantization_report=NF4_BF16_REPORT,
        trainable_report=TrainableParameterReport(
            trainable_parameters=1,
            total_parameters=2,
            trainable_tensor_count=1,
            only_lora_trainable=True,
        ),
    )

    record_nf4_loaded_model(run_paths, loaded_session)

    run_manifest = read_run_manifest(run_paths.run_manifest_path)
    frozen_check = run_manifest["pipeline_checks"]["base_weights_4bit_frozen"]
    assert frozen_check["status"] == "passed"
    assert run_manifest["quantization"] == dict(NF4_BF16_REPORT)
    assert run_manifest["weight_repo_id"] == "unsloth/Qwen3-14B"


def write_complete_checkpoint(run_paths: RunPaths, step: int) -> None:
    checkpoint_path = run_paths.checkpoint_dir / f"checkpoint-{step}"
    checkpoint_path.mkdir(parents=True)
    for filename in REQUIRED_CHECKPOINT_FILES:
        (checkpoint_path / filename).write_text("x", encoding="utf-8")


def raise_load_oom(
    settings: SftRunSettings,
    profile: TrainProfile,
    tokenizer: PreTrainedTokenizerBase,
    training_max_length: int,
) -> TrainingSession:
    raise RuntimeError("CUDA out of memory while loading")


def return_fixed_peak_vram(basis_description: str) -> PeakVramReading:
    return FIXED_PEAK_VRAM


def test_resume_nf4_run_records_model_load_oom_and_reraises(
    monkeypatch: pytest.MonkeyPatch,
    smoke_settings: SftRunSettings,
    prepared: PreparedData,
    session_report_stub: SessionReport,
    tiny_chat_tokenizer: PreTrainedTokenizerFast,
) -> None:
    with use_nf4_loading_path():
        run_paths = start_smoke_run(smoke_settings, prepared, session_report_stub)
    write_complete_checkpoint(run_paths, 2)
    monkeypatch.setattr(smoke_pipeline, "load_training_session", raise_load_oom)
    monkeypatch.setattr(qlora_4bit, "read_peak_vram", return_fixed_peak_vram)
    resume_settings = dataclasses.replace(
        smoke_settings, resume_run_dir=str(run_paths.run_dir)
    )

    with pytest.raises(RuntimeError, match="out of memory"):
        resume_nf4_run(
            resume_settings, tiny_chat_tokenizer, prepared, session_report_stub, None
        )

    run_manifest = read_run_manifest(run_paths.run_manifest_path)
    assert Path(run_paths.run_dir).name.endswith("nf4-b8x2-r64")
    assert (run_manifest["status"], run_manifest["failure_stage"]) == (
        "failed",
        "resume_model_load",
    )
    assert (run_manifest["peak_vram_gib"], run_manifest["peak_vram_basis"]) == (
        21.5,
        "fixed",
    )
    assert run_manifest["training_method"] == "4bit QLoRA SFT"
