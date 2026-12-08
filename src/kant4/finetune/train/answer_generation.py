from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypedDict, cast

import torch
from peft import PeftModel
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from kant4.rag.answering.validator import AnswerValidator
from kant4.shared_model.errors import OutputInvalidError

from .chat_tokenization import (
    GenerationBudget,
    PreparedRow,
    compute_generation_budget,
    list_context_source_ids,
    render_inference_prompt,
    resolve_end_of_turn_id,
)
from .jsonl_source import QaRecord
from .model_setup import (
    WeightIdentity,
    load_approved_tokenizer,
    load_quantized_base_model,
)
from .settings import SftRunSettings


class GenerationResult(TypedDict):
    record_id: str | None
    prompt_length: int
    max_new_tokens: int
    skip_reason: str | None
    generated_token_count: int
    stopped_by_end_token: bool
    answer_text: str | None
    rag_json_valid: bool | None
    rag_json_error: str | None


class TokenGeneratingModel(Protocol):
    @property
    def device(self) -> torch.device: ...

    def generate(
        self, *, input_ids: torch.Tensor, **generation_options: object
    ) -> torch.Tensor: ...


@dataclass(frozen=True)
class InferenceModel:
    model: PeftModel | TokenGeneratingModel
    tokenizer: PreTrainedTokenizerBase
    weight_identity: WeightIdentity


@dataclass(frozen=True)
class ReloadedGeneration:
    weight_identity: WeightIdentity
    generation: GenerationResult


def choose_generation_row(ordered_rows: Sequence[PreparedRow]) -> PreparedRow:
    if not ordered_rows:
        raise ValueError("답변을 생성할 선택 행이 없다. 데이터 준비 단계를 확인한다.")
    return min(
        ordered_rows, key=lambda prepared_row: prepared_row.example.prompt_length
    )


def _build_stop_token_ids(
    tokenizer: PreTrainedTokenizerBase, end_of_turn_id: int
) -> list[int]:
    eos_token_id = tokenizer.eos_token_id
    if isinstance(eos_token_id, int) and eos_token_id != end_of_turn_id:
        return [end_of_turn_id, eos_token_id]
    return [end_of_turn_id]


def find_rag_json_error(answer_text: str, record: QaRecord) -> str | None:
    try:
        AnswerValidator().validate_model_output(
            answer_text, list_context_source_ids(record)
        )
    except OutputInvalidError as error:
        return error.message
    return None


def _build_generation_result(
    record: QaRecord,
    budget: GenerationBudget,
    new_token_ids: list[int],
    stop_token_ids: list[int],
    answer_text: str | None,
) -> GenerationResult:
    rag_json_error = (
        None if answer_text is None else find_rag_json_error(answer_text, record)
    )
    return GenerationResult(
        record_id=record.record_id,
        prompt_length=budget["prompt_length"],
        max_new_tokens=budget["max_new_tokens"],
        skip_reason=budget["skip_reason"],
        generated_token_count=len(new_token_ids),
        stopped_by_end_token=bool(new_token_ids)
        and new_token_ids[-1] in stop_token_ids,
        answer_text=answer_text,
        rag_json_valid=None if answer_text is None else rag_json_error is None,
        rag_json_error=rag_json_error,
    )


def _decode_answer_text(
    tokenizer: PreTrainedTokenizerBase, new_token_ids: list[int]
) -> str:
    decoded_text = tokenizer.decode(new_token_ids, skip_special_tokens=True)
    if not isinstance(decoded_text, str):
        raise TypeError(
            "토크나이저 decode 가 한 문장이 아닌 "
            f"{type(decoded_text).__name__} 를 돌려줬다. 생성 토큰 형태를 확인한다."
        )
    return decoded_text.strip()


def generate_answer(
    model: PeftModel | TokenGeneratingModel,
    tokenizer: PreTrainedTokenizerBase,
    record: QaRecord,
    settings: SftRunSettings,
) -> GenerationResult:
    prompt = render_inference_prompt(tokenizer, record, settings.enable_thinking)
    budget = compute_generation_budget(len(prompt.token_ids), settings)
    if budget["skip_reason"] is not None:
        return _build_generation_result(record, budget, [], [], None)
    stop_token_ids = _build_stop_token_ids(
        tokenizer, resolve_end_of_turn_id(tokenizer, settings.end_of_turn_token)
    )
    input_ids = torch.tensor([prompt.token_ids], device=model.device)
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=budget["max_new_tokens"],
            do_sample=False,
            eos_token_id=stop_token_ids,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_token_ids = [
        int(token_id) for token_id in output_ids[0, len(prompt.token_ids) :].tolist()
    ]
    answer_text = _decode_answer_text(tokenizer, new_token_ids)
    return _build_generation_result(
        record, budget, new_token_ids, stop_token_ids, answer_text
    )


def load_adapter_for_inference(
    settings: SftRunSettings, adapter_dir: str | Path
) -> InferenceModel:
    from unsloth import FastLanguageModel

    base_model = load_quantized_base_model(settings, settings.max_total_tokens)
    adapter_model = PeftModel.from_pretrained(
        base_model.model, str(adapter_dir), is_trainable=False
    )
    FastLanguageModel.for_inference(adapter_model)
    adapter_tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
        str(adapter_dir)
    )
    return InferenceModel(
        model=adapter_model,
        tokenizer=adapter_tokenizer,
        weight_identity=base_model.weight_identity,
    )


def load_base_for_inference(settings: SftRunSettings) -> InferenceModel:
    from unsloth import FastLanguageModel

    base_model = load_quantized_base_model(settings, settings.max_total_tokens)
    FastLanguageModel.for_inference(base_model.model)
    return InferenceModel(
        model=cast(TokenGeneratingModel, base_model.model),
        tokenizer=load_approved_tokenizer(settings),
        weight_identity=base_model.weight_identity,
    )


def generate_with_saved_adapter(
    settings: SftRunSettings, adapter_dir: str | Path, record: QaRecord
) -> ReloadedGeneration:
    inference_model = load_adapter_for_inference(settings, adapter_dir)
    return ReloadedGeneration(
        weight_identity=inference_model.weight_identity,
        generation=generate_answer(
            inference_model.model, inference_model.tokenizer, record, settings
        ),
    )
