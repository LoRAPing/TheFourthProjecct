import torch
from peft import LoraConfig, PeftModel, get_peft_model
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from kant4.finetune.train.chat_tokenization import (
    DISCLOSURE_QA_SYSTEM_INSTRUCTION,
    DISCLOSURE_QA_USER_TEMPLATE,
)
from kant4.finetune.train.model_setup import (
    QuantizationReport,
    TrainableParameterReport,
)
from kant4.finetune.train.session_check import (
    FreeVramReport,
    SessionReport,
    StorageStatus,
)

TINY_PAD_TOKEN = "<|endoftext|>"
TINY_END_OF_TURN_TOKEN = "<|im_end|>"
TINY_UNKNOWN_TOKEN = "<unk>"
TINY_SPECIAL_TOKENS = (
    TINY_PAD_TOKEN,
    "<|im_start|>",
    TINY_END_OF_TURN_TOKEN,
    "<think>",
    "</think>",
    TINY_UNKNOWN_TOKEN,
)
TINY_CHAT_TEMPLATE = (
    "{%- for message in messages %}{{- '<|im_start|>' + message['role'] + '\n' }}"
    "{%- if message['role'] == 'assistant' and loop.last %}"
    "{{- '<think>\n\n</think>\n\n' }}{%- endif %}"
    "{{- message['content'] + '<|im_end|>\n' }}{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}"
    "{%- if enable_thinking is defined and enable_thinking is false %}"
    "{{- '<think>\n\n</think>\n\n' }}{%- endif %}{%- endif %}"
)
TINY_MODEL_SEED = 0
QUANTIZATION_STUB = QuantizationReport(
    load_in_4bit=False,
    quant_type=None,
    compute_dtype=None,
    double_quant=None,
    linear_4bit_module_count=0,
)
TRAINABLE_STUB = TrainableParameterReport(
    trainable_parameters=1,
    total_parameters=2,
    trainable_tensor_count=1,
    only_lora_trainable=True,
)


def read_token_id(tokenizer: PreTrainedTokenizerFast, token: str) -> int:
    token_id = tokenizer.convert_tokens_to_ids(token)
    if not isinstance(token_id, int):
        raise TypeError(f"{token!r} 의 토큰 ID 가 정수가 아니다: {token_id!r}")
    return token_id


def build_tiny_chat_tokenizer() -> PreTrainedTokenizerFast:
    characters = sorted(
        set(map(chr, range(32, 127)))
        | {"\n"}
        | set(map(chr, range(0xAC00, 0xD7A4)))
        | set(DISCLOSURE_QA_SYSTEM_INSTRUCTION + DISCLOSURE_QA_USER_TEMPLATE)
    )
    vocabulary = {
        token: index for index, token in enumerate([*TINY_SPECIAL_TOKENS, *characters])
    }
    backend = Tokenizer(
        models.WordLevel(vocab=vocabulary, unk_token=TINY_UNKNOWN_TOKEN)
    )
    backend.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), behavior="isolated")
    backend.decoder = decoders.Fuse()
    tiny_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token=TINY_UNKNOWN_TOKEN,
        pad_token=TINY_PAD_TOKEN,
        eos_token=TINY_END_OF_TURN_TOKEN,
    )
    tiny_tokenizer.add_tokens(
        ["<|im_start|>", "<think>", "</think>"], special_tokens=True
    )
    tiny_tokenizer.chat_template = TINY_CHAT_TEMPLATE
    return tiny_tokenizer


def build_tiny_base_model(tokenizer: PreTrainedTokenizerFast) -> Qwen3ForCausalLM:
    torch.manual_seed(TINY_MODEL_SEED)
    tiny_config = Qwen3Config(
        vocab_size=len(tokenizer),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=2048,
        pad_token_id=read_token_id(tokenizer, TINY_PAD_TOKEN),
        eos_token_id=read_token_id(tokenizer, TINY_END_OF_TURN_TOKEN),
    )
    return Qwen3ForCausalLM(tiny_config)


def build_tiny_lora_model(tokenizer: PreTrainedTokenizerFast) -> PeftModel:
    lora_config = LoraConfig(
        r=2, lora_alpha=2, target_modules=["q_proj", "v_proj"], lora_dropout=0.0
    )
    return get_peft_model(build_tiny_base_model(tokenizer), lora_config)


def build_session_report_stub() -> SessionReport:
    storage_status = StorageStatus(
        path="/content/runs",
        checked_path="/content",
        exists=False,
        writable=True,
        free_disk_gib=1.0,
    )
    return SessionReport(
        checked_at="2026-12-02T03:00:00+00:00",
        gpu_name=None,
        is_l4=False,
        bf16_supported=False,
        vram=FreeVramReport(free_vram_gib=None, total_vram_gib=None),
        python_version="3.13.0",
        torch_version="cpu",
        cuda_build=None,
        nvidia_driver_version=None,
        library_versions={},
        available_ram_gib=1.0,
        output_storage=storage_status,
        model_cache_storage=storage_status,
        drive_required=False,
        drive_mounted=False,
        resume=None,
    )
