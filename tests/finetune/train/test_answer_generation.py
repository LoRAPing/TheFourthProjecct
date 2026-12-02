import dataclasses
import sys
from types import ModuleType, SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")

from kant4.finetune.train import answer_generation
from kant4.finetune.train.answer_generation import (
    choose_generation_row,
    generate_answer,
    generate_with_saved_adapter,
    load_adapter_for_inference,
)
from kant4.finetune.train.chat_tokenization import TrainingExample
from kant4.finetune.train.jsonl_source import QaRecord
from kant4.finetune.train.model_setup import LoadedBaseModel, WeightIdentity
from kant4.finetune.train.sample_selection import PreparedRow

RECORD = QaRecord("영업이익 1,234억 원", "영업이익은?", "1,234억 원", "q1", None)
TRAINED_IDENTITY = WeightIdentity("Qwen/Qwen3-14B", None)


class FakeGenerationModel:
    device = torch.device("cpu")

    def __init__(self, new_token_ids):
        self.new_token_ids = new_token_ids
        self.generate_arguments = None

    def generate(self, **generate_arguments):
        self.generate_arguments = generate_arguments
        new_tokens = torch.tensor([self.new_token_ids])
        return torch.cat([generate_arguments["input_ids"], new_tokens], dim=1)


@pytest.fixture
def generation_tokenizer(fake_tokenizer_class):
    class GenerationTokenizer(fake_tokenizer_class):
        eos_token_id = 2
        pad_token_id = 0

        def decode(self, token_ids, skip_special_tokens=False):
            visible_ids = [token_id for token_id in token_ids if token_id >= 1000]
            return super().decode(visible_ids if skip_special_tokens else token_ids)

    return GenerationTokenizer()


def build_prepared_row(row_number, prompt_length):
    example = TrainingExample(
        [1] * prompt_length, [1] * prompt_length, [-100] * prompt_length, prompt_length
    )
    return PreparedRow(row_number, RECORD, example)


def test_choose_generation_row_picks_shortest_prompt():
    rows = [
        build_prepared_row(3, 900),
        build_prepared_row(7, 120),
        build_prepared_row(9, 400),
    ]

    assert choose_generation_row(rows).row_number == 7
    with pytest.raises(ValueError, match="선택 행이 없다"):
        choose_generation_row([])


def test_generate_answer_decodes_only_new_tokens_within_budget(
    generation_tokenizer, sft_settings
):
    answer_ids = generation_tokenizer.encode("1,234억 원", add_special_tokens=False)
    model = FakeGenerationModel([*answer_ids, 2])

    generation = generate_answer(model, generation_tokenizer, RECORD, sft_settings)

    arguments = model.generate_arguments
    assert generation["answer_text"] == "1,234억 원"
    assert generation["generated_token_count"] == len(answer_ids) + 1
    assert generation["stopped_by_end_token"] is True
    assert arguments["max_new_tokens"] == generation["max_new_tokens"] == 512
    assert arguments["eos_token_id"] == [2]
    assert arguments["do_sample"] is False
    assert arguments["input_ids"].shape[1] == generation["prompt_length"]


def test_generate_answer_skips_call_when_budget_is_too_small(
    generation_tokenizer, sft_settings
):
    tight_settings = dataclasses.replace(
        sft_settings, max_total_tokens=200, min_new_tokens=64
    )
    model = FakeGenerationModel([5])

    generation = generate_answer(model, generation_tokenizer, RECORD, tight_settings)

    assert model.generate_arguments is None
    assert generation["answer_text"] is None
    assert "최소 64 토큰" in generation["skip_reason"]


def test_load_adapter_for_inference_applies_adapter_to_same_base_path(
    monkeypatch, sft_settings
):
    calls = []
    fake_unsloth = ModuleType("unsloth")
    fake_unsloth.FastLanguageModel = SimpleNamespace(for_inference=calls.append)
    monkeypatch.setitem(sys.modules, "unsloth", fake_unsloth)
    monkeypatch.setattr(
        answer_generation,
        "load_quantized_base_model",
        lambda settings: LoadedBaseModel("base-model", "loader", TRAINED_IDENTITY, {}),
    )
    monkeypatch.setattr(
        answer_generation,
        "PeftModel",
        SimpleNamespace(
            from_pretrained=lambda model, adapter_dir, is_trainable: (
                calls.append((model, adapter_dir, is_trainable)) or "adapter-model"
            )
        ),
    )
    monkeypatch.setattr(
        answer_generation,
        "AutoTokenizer",
        SimpleNamespace(from_pretrained=lambda adapter_dir: f"tokenizer:{adapter_dir}"),
    )

    inference_model = load_adapter_for_inference(sft_settings, "final_adapter")

    assert calls == [("base-model", "final_adapter", False), "adapter-model"]
    assert inference_model.tokenizer == "tokenizer:final_adapter"
    assert inference_model.weight_identity == TRAINED_IDENTITY


def test_generate_with_saved_adapter_returns_identity_and_generation(
    monkeypatch, sft_settings
):
    monkeypatch.setattr(
        answer_generation,
        "load_adapter_for_inference",
        lambda settings, adapter_dir: SimpleNamespace(
            model="model", tokenizer="tokenizer", weight_identity=TRAINED_IDENTITY
        ),
    )
    monkeypatch.setattr(
        answer_generation,
        "generate_answer",
        lambda model, tokenizer, record, settings: {
            "answer_text": f"{model}/{tokenizer}"
        },
    )

    reloaded = generate_with_saved_adapter(sft_settings, "final_adapter", RECORD)

    assert reloaded.weight_identity == TRAINED_IDENTITY
    assert reloaded.generation == {"answer_text": "model/tokenizer"}
