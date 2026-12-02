import sys
from types import ModuleType, SimpleNamespace
from typing import ClassVar

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("trl")

from kant4.finetune.train import model_setup
from kant4.finetune.train.model_setup import (
    LoadedBaseModel,
    TrainingSession,
    WeightIdentity,
    attach_lora_adapter,
    describe_quantization,
    judge_base_weights_restore,
    load_approved_tokenizer,
    load_quantized_base_model,
    load_training_session,
    read_weight_identity,
    release_gpu_memory,
    release_training_session,
    require_session_model,
    summarize_trainable_parameters,
    verify_loader_tokenizer_matches,
)
from kant4.finetune.train.settings import SftRunSettings, TrainProfile

COMMIT_SHA = "c" * 40


class Linear4bit(torch.nn.Module):
    pass


class FakeQuantizedModel(torch.nn.Module):
    def __init__(self, quantization_config) -> None:
        super().__init__()
        self.first_layer = Linear4bit()
        self.second_layer = Linear4bit()
        self.config = SimpleNamespace(
            _name_or_path="unsloth/Qwen3-14B",
            _commit_hash=COMMIT_SHA,
            quantization_config=quantization_config,
        )


class FakeFastLanguageModel:
    calls: ClassVar[list[tuple[str, dict[str, object]]]] = []

    @classmethod
    def from_pretrained(cls, **load_arguments):
        cls.calls.append(("from_pretrained", load_arguments))
        return FakeQuantizedModel({"load_in_4bit": True}), "loader-tokenizer"

    @classmethod
    def get_peft_model(cls, model, **peft_arguments):
        cls.calls.append(("get_peft_model", peft_arguments))
        return "lora-model"


@pytest.fixture
def fake_unsloth(monkeypatch):
    FakeFastLanguageModel.calls = []
    unsloth_module = ModuleType("unsloth")
    unsloth_module.FastLanguageModel = FakeFastLanguageModel
    monkeypatch.setitem(sys.modules, "unsloth", unsloth_module)
    monkeypatch.setattr(model_setup, "configure_hub_timeout", lambda seconds: None)
    return FakeFastLanguageModel


def build_stub_session(model) -> TrainingSession:
    return TrainingSession(
        model=model,
        weight_identity=WeightIdentity(None, None),
        quantization_report={},
        trainable_report={},
    )


def test_load_approved_tokenizer_uses_model_revision_for_same_repository(monkeypatch):
    calls = []
    monkeypatch.setattr(model_setup, "configure_hub_timeout", calls.append)
    monkeypatch.setattr(
        model_setup,
        "AutoTokenizer",
        SimpleNamespace(
            from_pretrained=lambda tokenizer_id, revision: (
                calls.append((tokenizer_id, revision)) or "approved-tokenizer"
            )
        ),
    )
    settings = SftRunSettings(
        dataset_path="x.jsonl", dataset_type="raw_test", model_revision="d" * 40
    )

    assert load_approved_tokenizer(settings) == "approved-tokenizer"
    assert calls == [60.0, ("unsloth/Qwen3-14B", "d" * 40)]


def test_read_weight_identity_keeps_only_full_commit_sha():
    trained_model = FakeQuantizedModel(None)
    short_hash_model = FakeQuantizedModel(None)
    short_hash_model.config._commit_hash = "abc123"

    assert read_weight_identity(trained_model) == WeightIdentity(
        "unsloth/Qwen3-14B", COMMIT_SHA
    )
    assert read_weight_identity(short_hash_model) == WeightIdentity(
        "unsloth/Qwen3-14B", None
    )


@pytest.mark.parametrize(
    ("reloaded", "expected"),
    [
        (WeightIdentity("unsloth/Qwen3-14B", COMMIT_SHA), "passed"),
        (WeightIdentity("unsloth/Qwen3-14B", None), "unverified"),
        (WeightIdentity("unsloth/Qwen3-14B", "e" * 40), "mismatch"),
        (WeightIdentity("other/model", None), "mismatch"),
    ],
)
def test_judge_base_weights_restore_compares_known_values(reloaded, expected):
    trained = WeightIdentity("unsloth/Qwen3-14B", COMMIT_SHA)

    assert judge_base_weights_restore(trained, reloaded) == expected


def test_describe_quantization_reads_mapping_and_config_objects():
    mapping_report = describe_quantization(
        FakeQuantizedModel(
            {
                "load_in_4bit": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_compute_dtype": "bfloat16",
                "bnb_4bit_use_double_quant": True,
            }
        )
    )
    object_report = describe_quantization(
        FakeQuantizedModel(SimpleNamespace(to_dict=lambda: {"load_in_4bit": False}))
    )

    assert mapping_report == {
        "load_in_4bit": True,
        "quant_type": "nf4",
        "compute_dtype": "bfloat16",
        "double_quant": True,
        "linear_4bit_module_count": 2,
    }
    assert (object_report["load_in_4bit"], object_report["quant_type"]) == (False, None)


def test_load_quantized_base_model_loads_exact_name_in_4bit(fake_unsloth, sft_settings):
    loaded_base_model = load_quantized_base_model(sft_settings)

    load_arguments = fake_unsloth.calls[0][1]
    assert load_arguments["model_name"] == "unsloth/Qwen3-14B"
    assert load_arguments["load_in_4bit"] is True
    assert load_arguments["use_exact_model_name"] is True
    assert load_arguments["max_seq_length"] == 2048
    assert load_arguments["dtype"] == torch.bfloat16
    assert loaded_base_model.weight_identity == WeightIdentity(
        "unsloth/Qwen3-14B", COMMIT_SHA
    )
    assert loaded_base_model.quantization_report["linear_4bit_module_count"] == 2


def test_attach_lora_adapter_passes_profile_and_fixed_lora_settings(
    fake_unsloth, sft_settings
):
    lora_model = attach_lora_adapter("base", TrainProfile(1, 16, 32, 32), sft_settings)

    peft_arguments = fake_unsloth.calls[0][1]
    assert lora_model == "lora-model"
    assert (peft_arguments["r"], peft_arguments["lora_alpha"]) == (32, 32)
    assert peft_arguments["lora_dropout"] == 0.0
    assert peft_arguments["target_modules"] == list(sft_settings.lora_target_modules)
    assert peft_arguments["use_gradient_checkpointing"] == "unsloth"
    assert peft_arguments["random_state"] == 3407


def test_verify_loader_tokenizer_matches_compares_template_size_and_tokens(
    fake_tokenizer_class,
):
    class SizedTokenizer(fake_tokenizer_class):
        def __len__(self) -> int:
            return 100

    approved = SizedTokenizer()

    assert verify_loader_tokenizer_matches(approved, SizedTokenizer()) is True
    assert (
        verify_loader_tokenizer_matches(approved, SizedTokenizer(chat_template="other"))
        is False
    )


def test_summarize_trainable_parameters_confirms_only_lora_trains(
    tiny_lora_model_factory,
):
    trainable_report = summarize_trainable_parameters(tiny_lora_model_factory())

    assert trainable_report["only_lora_trainable"] is True
    assert (
        0
        < trainable_report["trainable_parameters"]
        < trainable_report["total_parameters"]
    )
    assert trainable_report["trainable_tensor_count"] == 4


def test_load_training_session_stops_on_loader_tokenizer_mismatch(
    monkeypatch, sft_settings
):
    loaded_base_model = LoadedBaseModel(
        model="base",
        loader_tokenizer="loader",
        weight_identity=WeightIdentity("unsloth/Qwen3-14B", None),
        quantization_report={"load_in_4bit": True},
    )
    monkeypatch.setattr(
        model_setup, "load_quantized_base_model", lambda settings: loaded_base_model
    )
    monkeypatch.setattr(
        model_setup, "attach_lora_adapter", lambda model, profile, settings: "lora"
    )
    monkeypatch.setattr(
        model_setup, "summarize_trainable_parameters", lambda model: {"ok": True}
    )
    monkeypatch.setattr(
        model_setup,
        "verify_loader_tokenizer_matches",
        lambda approved, loader: approved == "approved",
    )

    session = load_training_session(
        sft_settings, TrainProfile(8, 2, 64, 64), "approved"
    )

    assert (session.model, session.weight_identity, session.trainable_report) == (
        "lora",
        loaded_base_model.weight_identity,
        {"ok": True},
    )
    with pytest.raises(ValueError, match="승인된 토크나이저와 다르다"):
        load_training_session(sft_settings, TrainProfile(8, 2, 64, 64), "different")


def test_release_training_session_drops_model_and_reports_vram(monkeypatch):
    monkeypatch.setattr(
        model_setup,
        "read_free_vram",
        lambda: {"free_vram_gib": 22.0, "total_vram_gib": 22.5},
    )
    session = build_stub_session("lora")

    free_vram = release_training_session(session)

    assert session.model is None
    assert free_vram == {"free_vram_gib": 22.0, "total_vram_gib": 22.5}
    with pytest.raises(ValueError, match="이미 해제됐다"):
        require_session_model(session)


def test_release_gpu_memory_reports_none_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert release_gpu_memory() == {"free_vram_gib": None, "total_vram_gib": None}
    assert require_session_model(build_stub_session("lora")) == "lora"
