import sys
from collections.abc import Callable
from types import ModuleType, SimpleNamespace
from typing import ClassVar

import pytest
import torch
from peft import PeftModel
from transformers import (
    PreTrainedModel,
    PreTrainedTokenizerBase,
    PreTrainedTokenizerFast,
    Qwen3ForCausalLM,
)

from kant4.finetune.train import model_setup
from kant4.finetune.train.model_setup import (
    LoadedBaseModel,
    TrainableParameterReport,
    TrainingSession,
    WeightIdentity,
    attach_lora_adapter,
    describe_quantization,
    judge_base_weights_restore,
    load_approved_tokenizer,
    load_quantized_base_model,
    load_training_session,
    read_max_position_embeddings,
    read_weight_identity,
    reject_unsupported_sequence_length,
    release_gpu_memory,
    release_training_session,
    require_session_model,
    summarize_trainable_parameters,
    verify_loader_tokenizer_matches,
)
from kant4.finetune.train.session_check import FreeVramReport
from kant4.finetune.train.settings import SftRunSettings, TrainProfile
from tests.finetune.train.stack_builders import (
    QUANTIZATION_STUB,
    TRAINABLE_STUB,
    build_tiny_chat_tokenizer,
)

COMMIT_SHA = "c" * 40
LORA_MODEL_SENTINEL = object()
QWEN3_MAX_POSITION_EMBEDDINGS = 40960


class Linear8bitLt(torch.nn.Module):
    def __init__(self, weight_dtype: torch.dtype = torch.int8) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.zeros(2, 2, dtype=weight_dtype), requires_grad=False
        )


class FakeQuantizedModel(torch.nn.Module):
    def __init__(
        self, quantization_config: object, commit_hash: str = COMMIT_SHA
    ) -> None:
        super().__init__()
        self.first_layer = Linear8bitLt()
        self.second_layer = Linear8bitLt()
        self.config = SimpleNamespace(
            _name_or_path="unsloth/Qwen3-14B",
            _commit_hash=commit_hash,
            quantization_config=quantization_config,
        )


class FakeFastLanguageModel:
    calls: ClassVar[list[tuple[str, dict[str, object]]]] = []

    @classmethod
    def from_pretrained(
        cls, **load_arguments: object
    ) -> tuple[FakeQuantizedModel, str]:
        cls.calls.append(("from_pretrained", load_arguments))
        return FakeQuantizedModel({"load_in_8bit": True}), "loader-tokenizer"

    @classmethod
    def get_peft_model(cls, model: object, **peft_arguments: object) -> object:
        cls.calls.append(("get_peft_model", peft_arguments))
        return LORA_MODEL_SENTINEL


class FakeAutoConfig:
    max_position_embeddings: ClassVar[int | None] = QWEN3_MAX_POSITION_EMBEDDINGS
    calls: ClassVar[list[tuple[str, str | None]]] = []

    @classmethod
    def from_pretrained(
        cls, model_id: str, revision: str | None = None
    ) -> SimpleNamespace:
        cls.calls.append((model_id, revision))
        return SimpleNamespace(max_position_embeddings=cls.max_position_embeddings)


@pytest.fixture
def fake_auto_config(monkeypatch: pytest.MonkeyPatch) -> type[FakeAutoConfig]:
    FakeAutoConfig.max_position_embeddings = QWEN3_MAX_POSITION_EMBEDDINGS
    FakeAutoConfig.calls = []
    monkeypatch.setattr(model_setup, "AutoConfig", FakeAutoConfig)
    return FakeAutoConfig


@pytest.fixture
def fake_unsloth(
    monkeypatch: pytest.MonkeyPatch, fake_auto_config: type[FakeAutoConfig]
) -> type[FakeFastLanguageModel]:
    FakeFastLanguageModel.calls = []
    hub_timeouts: list[float] = []
    unsloth_module = ModuleType("unsloth")
    monkeypatch.setattr(
        unsloth_module, "FastLanguageModel", FakeFastLanguageModel, raising=False
    )
    monkeypatch.setitem(sys.modules, "unsloth", unsloth_module)
    monkeypatch.setattr(model_setup, "configure_hub_timeout", hub_timeouts.append)
    return FakeFastLanguageModel


def build_stub_session(model: PeftModel) -> TrainingSession:
    return TrainingSession(
        model=model,
        weight_identity=WeightIdentity(None, None),
        quantization_report=QUANTIZATION_STUB,
        trainable_report=TRAINABLE_STUB,
    )


def test_load_approved_tokenizer_uses_model_revision_for_same_repository(
    monkeypatch: pytest.MonkeyPatch, tiny_chat_tokenizer: PreTrainedTokenizerFast
) -> None:
    calls: list[object] = []

    def load_tokenizer(
        tokenizer_id: str, revision: str | None
    ) -> PreTrainedTokenizerFast:
        calls.append((tokenizer_id, revision))
        return tiny_chat_tokenizer

    monkeypatch.setattr(model_setup, "configure_hub_timeout", calls.append)
    monkeypatch.setattr(
        model_setup, "AutoTokenizer", SimpleNamespace(from_pretrained=load_tokenizer)
    )
    settings = SftRunSettings(
        dataset_path="x.jsonl", dataset_type="raw_test", model_revision="d" * 40
    )

    assert load_approved_tokenizer(settings) is tiny_chat_tokenizer
    assert calls == [60.0, ("unsloth/Qwen3-14B", "d" * 40)]


def test_read_weight_identity_keeps_only_full_commit_sha() -> None:
    trained_model = FakeQuantizedModel(None)
    short_hash_model = FakeQuantizedModel(None, commit_hash="abc123")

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
def test_judge_base_weights_restore_compares_known_values(
    reloaded: WeightIdentity, expected: str
) -> None:
    trained = WeightIdentity("unsloth/Qwen3-14B", COMMIT_SHA)

    assert judge_base_weights_restore(trained, reloaded) == expected


def test_describe_quantization_reads_mapping_and_config_objects() -> None:
    mapping_report = describe_quantization(FakeQuantizedModel({"load_in_8bit": True}))
    object_report = describe_quantization(
        FakeQuantizedModel(SimpleNamespace(to_dict=lambda: {"load_in_4bit": True}))
    )

    assert mapping_report == {
        "load_in_8bit": True,
        "load_in_4bit": False,
        "linear_8bit_module_count": 2,
        "int8_weight_module_count": 2,
    }
    assert (object_report["load_in_8bit"], object_report["load_in_4bit"]) == (
        False,
        True,
    )


def test_describe_quantization_counts_only_int8_weights_among_8bit_modules() -> None:
    model_with_float_weight = FakeQuantizedModel({"load_in_8bit": True})
    model_with_float_weight.second_layer = Linear8bitLt(torch.float16)

    quantization_report = describe_quantization(model_with_float_weight)

    assert (
        quantization_report["linear_8bit_module_count"],
        quantization_report["int8_weight_module_count"],
    ) == (2, 1)


def test_load_quantized_base_model_loads_exact_name_in_8bit(
    fake_unsloth: type[FakeFastLanguageModel],
    fake_auto_config: type[FakeAutoConfig],
    sft_settings: SftRunSettings,
) -> None:
    loaded_base_model = load_quantized_base_model(sft_settings, 4097)

    load_arguments = fake_unsloth.calls[0][1]
    assert fake_auto_config.calls == [("unsloth/Qwen3-14B", None)]
    assert load_arguments["model_name"] == "unsloth/Qwen3-14B"
    assert load_arguments["load_in_8bit"] is True
    assert load_arguments["load_in_4bit"] is False
    assert load_arguments["use_exact_model_name"] is True
    assert load_arguments["max_seq_length"] == 4097
    assert load_arguments["dtype"] == torch.bfloat16
    assert loaded_base_model.weight_identity == WeightIdentity(
        "unsloth/Qwen3-14B", COMMIT_SHA
    )
    assert (
        loaded_base_model.quantization_report["linear_8bit_module_count"],
        loaded_base_model.quantization_report["int8_weight_module_count"],
    ) == (2, 2)


@pytest.mark.parametrize(
    ("max_position_embeddings", "expected_message"),
    [
        (
            4096,
            "학습 길이 4097 토큰이 unsloth/Qwen3-14B 의 max_position_embeddings 4096",
        ),
        (None, "max_position_embeddings 를 읽지 못했다"),
    ],
)
def test_load_quantized_base_model_stops_before_loading_unsupported_length(
    fake_unsloth: type[FakeFastLanguageModel],
    fake_auto_config: type[FakeAutoConfig],
    sft_settings: SftRunSettings,
    max_position_embeddings: int | None,
    expected_message: str,
) -> None:
    fake_auto_config.max_position_embeddings = max_position_embeddings

    with pytest.raises(ValueError, match=expected_message):
        load_quantized_base_model(sft_settings, 4097)

    assert fake_unsloth.calls == []


def test_read_max_position_embeddings_reads_model_revision(
    fake_auto_config: type[FakeAutoConfig],
) -> None:
    settings = SftRunSettings(
        dataset_path="x.jsonl", dataset_type="raw_test", model_revision="d" * 40
    )

    assert read_max_position_embeddings(settings) == QWEN3_MAX_POSITION_EMBEDDINGS
    assert fake_auto_config.calls == [("unsloth/Qwen3-14B", "d" * 40)]


def test_reject_unsupported_sequence_length_accepts_model_limit(
    fake_auto_config: type[FakeAutoConfig], sft_settings: SftRunSettings
) -> None:
    fake_auto_config.max_position_embeddings = 4097

    reject_unsupported_sequence_length(sft_settings, 4097)

    with pytest.raises(ValueError, match="include_over_limit_samples=False"):
        reject_unsupported_sequence_length(sft_settings, 4098)


def test_attach_lora_adapter_passes_profile_and_fixed_lora_settings(
    fake_unsloth: type[FakeFastLanguageModel],
    sft_settings: SftRunSettings,
    tiny_base_model_factory: Callable[[], Qwen3ForCausalLM],
) -> None:
    lora_model = attach_lora_adapter(
        tiny_base_model_factory(), TrainProfile(1, 16, 32, 32), sft_settings
    )

    peft_arguments = fake_unsloth.calls[0][1]
    assert lora_model is LORA_MODEL_SENTINEL
    assert (peft_arguments["r"], peft_arguments["lora_alpha"]) == (32, 32)
    assert peft_arguments["lora_dropout"] == 0.0
    assert peft_arguments["target_modules"] == list(sft_settings.lora_target_modules)
    assert peft_arguments["use_gradient_checkpointing"] == "unsloth"
    assert peft_arguments["random_state"] == 3407


def test_verify_loader_tokenizer_matches_compares_template_size_and_tokens(
    tiny_chat_tokenizer: PreTrainedTokenizerFast,
) -> None:
    other_template_tokenizer = build_tiny_chat_tokenizer()
    other_template_tokenizer.chat_template = "other"

    assert (
        verify_loader_tokenizer_matches(
            tiny_chat_tokenizer, build_tiny_chat_tokenizer()
        )
        is True
    )
    assert (
        verify_loader_tokenizer_matches(tiny_chat_tokenizer, other_template_tokenizer)
        is False
    )


def test_summarize_trainable_parameters_confirms_only_lora_trains(
    tiny_lora_model_factory: Callable[[], PeftModel],
) -> None:
    trainable_report = summarize_trainable_parameters(tiny_lora_model_factory())

    assert trainable_report["only_lora_trainable"] is True
    assert (
        0
        < trainable_report["trainable_parameters"]
        < trainable_report["total_parameters"]
    )
    assert trainable_report["trainable_tensor_count"] == 4


def patch_training_session_loaders(
    monkeypatch: pytest.MonkeyPatch,
    loaded_base_model: LoadedBaseModel,
    lora_model: PeftModel,
    approved_tokenizer: PreTrainedTokenizerBase,
) -> list[int]:
    loaded_lengths: list[int] = []

    def load_base_model(
        settings: SftRunSettings, max_seq_length: int
    ) -> LoadedBaseModel:
        loaded_lengths.append(max_seq_length)
        return loaded_base_model

    def attach_stub_adapter(
        model: PreTrainedModel, profile: TrainProfile, settings: SftRunSettings
    ) -> PeftModel:
        return lora_model

    def summarize_stub_parameters(model: PeftModel) -> TrainableParameterReport:
        return TRAINABLE_STUB

    def match_only_approved_tokenizer(
        approved: PreTrainedTokenizerBase, loader: PreTrainedTokenizerBase
    ) -> bool:
        return approved is approved_tokenizer

    monkeypatch.setattr(model_setup, "load_quantized_base_model", load_base_model)
    monkeypatch.setattr(model_setup, "attach_lora_adapter", attach_stub_adapter)
    monkeypatch.setattr(
        model_setup, "summarize_trainable_parameters", summarize_stub_parameters
    )
    monkeypatch.setattr(
        model_setup, "verify_loader_tokenizer_matches", match_only_approved_tokenizer
    )
    return loaded_lengths


def test_load_training_session_stops_on_loader_tokenizer_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    sft_settings: SftRunSettings,
    tiny_chat_tokenizer: PreTrainedTokenizerFast,
    tiny_base_model_factory: Callable[[], Qwen3ForCausalLM],
    tiny_lora_model_factory: Callable[[], PeftModel],
) -> None:
    lora_model = tiny_lora_model_factory()
    loaded_base_model = LoadedBaseModel(
        model=tiny_base_model_factory(),
        loader_tokenizer=tiny_chat_tokenizer,
        weight_identity=WeightIdentity("unsloth/Qwen3-14B", None),
        quantization_report=QUANTIZATION_STUB,
    )

    loaded_lengths = patch_training_session_loaders(
        monkeypatch, loaded_base_model, lora_model, tiny_chat_tokenizer
    )

    session = load_training_session(
        sft_settings, TrainProfile(8, 2, 64, 64), tiny_chat_tokenizer, 4097
    )

    assert loaded_lengths == [4097]
    assert session.model is lora_model
    assert session.weight_identity == loaded_base_model.weight_identity
    assert session.trainable_report == TRAINABLE_STUB
    with pytest.raises(ValueError, match="승인된 토크나이저와 다르다"):
        load_training_session(
            sft_settings, TrainProfile(8, 2, 64, 64), build_tiny_chat_tokenizer(), 4096
        )


def test_release_training_session_drops_model_and_reports_vram(
    monkeypatch: pytest.MonkeyPatch, tiny_lora_model_factory: Callable[[], PeftModel]
) -> None:
    def read_ample_free_vram() -> FreeVramReport:
        return FreeVramReport(free_vram_gib=22.0, total_vram_gib=22.5)

    monkeypatch.setattr(model_setup, "read_free_vram", read_ample_free_vram)
    session = build_stub_session(tiny_lora_model_factory())

    free_vram = release_training_session(session)

    assert session.model is None
    assert free_vram == {"free_vram_gib": 22.0, "total_vram_gib": 22.5}
    with pytest.raises(ValueError, match="이미 해제됐다"):
        require_session_model(session)


def test_release_gpu_memory_reports_none_without_cuda(
    monkeypatch: pytest.MonkeyPatch, tiny_lora_model_factory: Callable[[], PeftModel]
) -> None:
    lora_model = tiny_lora_model_factory()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert release_gpu_memory() == {"free_vram_gib": None, "total_vram_gib": None}
    assert require_session_model(build_stub_session(lora_model)) is lora_model
