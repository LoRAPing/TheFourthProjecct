import dataclasses
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from peft import PeftModel
from transformers import PreTrainedModel, PreTrainedTokenizerFast, Qwen3ForCausalLM

from kant4.finetune.train import answer_generation
from kant4.finetune.train.answer_generation import (
    GenerationResult,
    InferenceModel,
    choose_generation_row,
    generate_answer,
    generate_with_saved_adapter,
    load_adapter_for_inference,
)
from kant4.finetune.train.chat_tokenization import TrainingExample
from kant4.finetune.train.jsonl_source import QaRecord
from kant4.finetune.train.model_setup import LoadedBaseModel, WeightIdentity
from kant4.finetune.train.sample_selection import PreparedRow
from kant4.finetune.train.settings import SftRunSettings
from tests.finetune.train.stack_builders import (
    QUANTIZATION_STUB,
    TINY_END_OF_TURN_TOKEN,
    read_token_id,
)

RECORD = QaRecord("영업이익 1,234억 원", "영업이익은?", "1,234억 원", "q1", None)
TRAINED_IDENTITY = WeightIdentity("Qwen/Qwen3-14B", None)
FIXED_GENERATION = GenerationResult(
    record_id="q1",
    prompt_length=10,
    max_new_tokens=16,
    skip_reason=None,
    generated_token_count=3,
    stopped_by_end_token=True,
    answer_text="모델 답변",
)


class FakeGenerationModel:
    device = torch.device("cpu")

    def __init__(self, new_token_ids: list[int]) -> None:
        self.new_token_ids = new_token_ids
        self.generate_options: dict[str, object] | None = None

    def generate(
        self, *, input_ids: torch.Tensor, **generation_options: object
    ) -> torch.Tensor:
        self.generate_options = {"input_ids": input_ids, **generation_options}
        return torch.cat([input_ids, torch.tensor([self.new_token_ids])], dim=1)


def build_prepared_row(row_number: int, prompt_length: int) -> PreparedRow:
    example = TrainingExample(
        [1] * prompt_length, [1] * prompt_length, [-100] * prompt_length, prompt_length
    )
    return PreparedRow(row_number, RECORD, example)


def test_choose_generation_row_picks_shortest_prompt() -> None:
    rows = [
        build_prepared_row(3, 900),
        build_prepared_row(7, 120),
        build_prepared_row(9, 400),
    ]

    assert choose_generation_row(rows).row_number == 7
    with pytest.raises(ValueError, match="선택 행이 없다"):
        choose_generation_row([])


def test_generate_answer_decodes_only_new_tokens_within_budget(
    tiny_chat_tokenizer: PreTrainedTokenizerFast, sft_settings: SftRunSettings
) -> None:
    answer_ids = tiny_chat_tokenizer.encode("1,234억 원", add_special_tokens=False)
    end_of_turn_id = read_token_id(tiny_chat_tokenizer, TINY_END_OF_TURN_TOKEN)
    model = FakeGenerationModel([*answer_ids, end_of_turn_id])

    generation = generate_answer(model, tiny_chat_tokenizer, RECORD, sft_settings)

    generate_options = model.generate_options
    assert generate_options is not None
    prompt_ids = generate_options["input_ids"]
    assert isinstance(prompt_ids, torch.Tensor)
    assert generation["answer_text"] == "1,234억 원"
    assert generation["generated_token_count"] == len(answer_ids) + 1
    assert generation["stopped_by_end_token"] is True
    assert generate_options["max_new_tokens"] == generation["max_new_tokens"] == 512
    assert generate_options["eos_token_id"] == [end_of_turn_id]
    assert generate_options["do_sample"] is False
    assert prompt_ids.shape[1] == generation["prompt_length"]


def test_generate_answer_skips_call_when_budget_is_too_small(
    tiny_chat_tokenizer: PreTrainedTokenizerFast, sft_settings: SftRunSettings
) -> None:
    tight_settings = dataclasses.replace(
        sft_settings, max_total_tokens=200, min_new_tokens=64
    )
    model = FakeGenerationModel([5])

    generation = generate_answer(model, tiny_chat_tokenizer, RECORD, tight_settings)

    skip_reason = generation["skip_reason"]
    assert model.generate_options is None
    assert generation["answer_text"] is None
    assert skip_reason is not None
    assert "최소 64 토큰" in skip_reason


def patch_adapter_loaders_recording_calls(
    monkeypatch: pytest.MonkeyPatch,
    base_model: Qwen3ForCausalLM,
    adapter_model: PeftModel,
    tokenizer: PreTrainedTokenizerFast,
) -> list[object]:
    calls: list[object] = []

    def load_base_model(
        settings: SftRunSettings, max_seq_length: int
    ) -> LoadedBaseModel:
        calls.append(max_seq_length)
        return LoadedBaseModel(
            base_model, tokenizer, TRAINED_IDENTITY, QUANTIZATION_STUB
        )

    def load_adapter(
        model: PreTrainedModel, adapter_dir: str, is_trainable: bool
    ) -> PeftModel:
        calls.append((model, adapter_dir, is_trainable))
        return adapter_model

    def load_adapter_tokenizer(adapter_dir: str) -> PreTrainedTokenizerFast:
        calls.append(adapter_dir)
        return tokenizer

    fake_unsloth = ModuleType("unsloth")
    monkeypatch.setattr(
        fake_unsloth,
        "FastLanguageModel",
        SimpleNamespace(for_inference=calls.append),
        raising=False,
    )
    monkeypatch.setitem(sys.modules, "unsloth", fake_unsloth)
    monkeypatch.setattr(answer_generation, "load_quantized_base_model", load_base_model)
    monkeypatch.setattr(
        answer_generation, "PeftModel", SimpleNamespace(from_pretrained=load_adapter)
    )
    monkeypatch.setattr(
        answer_generation,
        "AutoTokenizer",
        SimpleNamespace(from_pretrained=load_adapter_tokenizer),
    )
    return calls


def test_load_adapter_for_inference_applies_adapter_to_same_base_path(
    monkeypatch: pytest.MonkeyPatch,
    sft_settings: SftRunSettings,
    tiny_chat_tokenizer: PreTrainedTokenizerFast,
    tiny_base_model_factory: Callable[[], Qwen3ForCausalLM],
    tiny_lora_model_factory: Callable[[], PeftModel],
) -> None:
    base_model = tiny_base_model_factory()
    adapter_model = tiny_lora_model_factory()
    calls = patch_adapter_loaders_recording_calls(
        monkeypatch, base_model, adapter_model, tiny_chat_tokenizer
    )

    inference_model = load_adapter_for_inference(sft_settings, "final_adapter")

    assert calls == [
        sft_settings.max_total_tokens,
        (base_model, "final_adapter", False),
        adapter_model,
        "final_adapter",
    ]
    assert inference_model.model is adapter_model
    assert inference_model.tokenizer is tiny_chat_tokenizer
    assert inference_model.weight_identity == TRAINED_IDENTITY


def test_generate_with_saved_adapter_returns_identity_and_generation(
    monkeypatch: pytest.MonkeyPatch,
    sft_settings: SftRunSettings,
    tiny_chat_tokenizer: PreTrainedTokenizerFast,
    tiny_lora_model_factory: Callable[[], PeftModel],
) -> None:
    adapter_model = tiny_lora_model_factory()
    received_inputs: list[tuple[object, object]] = []

    def load_inference_model(
        settings: SftRunSettings, adapter_dir: str | Path
    ) -> InferenceModel:
        return InferenceModel(adapter_model, tiny_chat_tokenizer, TRAINED_IDENTITY)

    def generate_fixed_answer(
        model: object, tokenizer: object, record: QaRecord, settings: SftRunSettings
    ) -> GenerationResult:
        received_inputs.append((model, tokenizer))
        return FIXED_GENERATION

    monkeypatch.setattr(
        answer_generation, "load_adapter_for_inference", load_inference_model
    )
    monkeypatch.setattr(answer_generation, "generate_answer", generate_fixed_answer)

    reloaded = generate_with_saved_adapter(sft_settings, "final_adapter", RECORD)

    assert reloaded.weight_identity == TRAINED_IDENTITY
    assert reloaded.generation == FIXED_GENERATION
    assert len(received_inputs) == 1
    assert received_inputs[0][0] is adapter_model
    assert received_inputs[0][1] is tiny_chat_tokenizer
