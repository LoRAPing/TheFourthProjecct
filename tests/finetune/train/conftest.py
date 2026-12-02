import json
import re
from pathlib import Path

import pytest

from kant4.finetune.train.chat_tokenization import ChatMessage
from kant4.finetune.train.prompts import (
    DISCLOSURE_QA_SYSTEM_INSTRUCTION,
    DISCLOSURE_QA_USER_TEMPLATE,
)
from kant4.finetune.train.settings import SftRunSettings

SPECIAL_TOKEN_IDS = {"<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3, "</think>": 4}
CHARACTER_ID_OFFSET = 1000
SPECIAL_TOKEN_PATTERN = re.compile(
    "(" + "|".join(map(re.escape, SPECIAL_TOKEN_IDS)) + ")"
)
EMPTY_THINK_BLOCK = "<think>\n\n</think>\n\n"
QWEN3_STYLE_CHAT_TEMPLATE = (
    "{%- if enable_thinking is defined and enable_thinking is false %}"
)


class FakeQwenTokenizer:
    unk_token_id = None

    def __init__(
        self,
        chat_template: str | None = QWEN3_STYLE_CHAT_TEMPLATE,
        think_block_on_last_assistant: bool = True,
    ) -> None:
        self.chat_template = chat_template
        self.think_block_on_last_assistant = think_block_on_last_assistant
        self.received_template_kwargs: list[dict[str, bool]] = []

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        assert add_special_tokens is False
        token_ids: list[int] = []
        for text_piece in SPECIAL_TOKEN_PATTERN.split(text):
            if text_piece in SPECIAL_TOKEN_IDS:
                token_ids.append(SPECIAL_TOKEN_IDS[text_piece])
            else:
                token_ids.extend(
                    CHARACTER_ID_OFFSET + ord(character) for character in text_piece
                )
        return token_ids

    def decode(self, token_ids: list[int]) -> str:
        token_by_id = {token_id: token for token, token_id in SPECIAL_TOKEN_IDS.items()}
        return "".join(
            token_by_id.get(token_id) or chr(token_id - CHARACTER_ID_OFFSET)
            for token_id in token_ids
        )

    def convert_tokens_to_ids(self, tokens: str) -> int | None:
        return SPECIAL_TOKEN_IDS.get(tokens)

    def apply_chat_template(
        self,
        conversation: list[ChatMessage],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        **template_kwargs: bool,
    ) -> str:
        assert tokenize is False
        self.received_template_kwargs.append(dict(template_kwargs))
        rendered_text = ""
        for message_index, message in enumerate(conversation):
            is_last_assistant = (
                message["role"] == "assistant"
                and message_index == len(conversation) - 1
            )
            think_block = EMPTY_THINK_BLOCK if is_last_assistant else ""
            if not self.think_block_on_last_assistant:
                think_block = ""
            rendered_text += (
                f"<|im_start|>{message['role']}\n{think_block}{message['content']}"
            )
            rendered_text += "<|im_end|>\n"
        if add_generation_prompt:
            rendered_text += "<|im_start|>assistant\n"
            if template_kwargs.get("enable_thinking") is False:
                rendered_text += EMPTY_THINK_BLOCK
        return rendered_text


@pytest.fixture
def fake_tokenizer() -> FakeQwenTokenizer:
    return FakeQwenTokenizer()


@pytest.fixture
def fake_tokenizer_class() -> type[FakeQwenTokenizer]:
    return FakeQwenTokenizer


@pytest.fixture
def sft_settings() -> SftRunSettings:
    return SftRunSettings(
        dataset_path="data/finetune/raw_test.jsonl", dataset_type="raw_test"
    )


SMOKE_SENTENCE = "당기 매출액은 전기 대비 12.5% 증가했다. "
SMOKE_CONTEXT_REPEATS = (2, 3, 25, 4, 5, 6, 7, 8, 3)
SMOKE_TOO_LONG_REPEATS = 60
TINY_SPECIAL_TOKENS = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<unk>",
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


def build_smoke_record(record_id: str, repeat: int) -> dict[str, str]:
    return {
        "id": record_id,
        "context": SMOKE_SENTENCE * repeat,
        "question": "당기 매출액 증가율은?",
        "reference_answer": "전기 대비 12.5% 증가했다.",
    }


@pytest.fixture
def smoke_dataset_path(tmp_path) -> Path:
    dataset_lines = [
        json.dumps(build_smoke_record(f"q{index}", repeat), ensure_ascii=False)
        for index, repeat in enumerate(SMOKE_CONTEXT_REPEATS, start=1)
    ]
    dataset_lines[3:3] = [
        "",
        "{oops",
        json.dumps(
            {"id": "missing", "context": "지문", "question": "질문"}, ensure_ascii=False
        ),
        json.dumps(
            build_smoke_record("too-long", SMOKE_TOO_LONG_REPEATS), ensure_ascii=False
        ),
    ]
    dataset_path = tmp_path / "raw_test.jsonl"
    dataset_path.write_text("\n".join(dataset_lines) + "\n", encoding="utf-8")
    return dataset_path


@pytest.fixture
def smoke_settings(tmp_path, smoke_dataset_path) -> SftRunSettings:
    return SftRunSettings(
        dataset_path=str(smoke_dataset_path),
        dataset_type="raw_test",
        output_root=str(tmp_path / "runs"),
        max_total_tokens=1024,
        long_sample_min_tokens=500,
        optimizer="adamw_torch",
        bf16=False,
        max_new_tokens=16,
        min_new_tokens=4,
    )


@pytest.fixture
def session_report_stub() -> dict[str, object]:
    return {
        "checked_at": "2026-12-02T03:00:00+00:00",
        "gpu_name": None,
        "is_l4": False,
        "bf16_supported": False,
        "vram": {"free_vram_gib": None, "total_vram_gib": None},
        "python_version": "3.13.0",
        "torch_version": "cpu",
        "cuda_build": None,
        "nvidia_driver_version": None,
        "library_versions": {},
        "available_ram_gib": 1.0,
        "output_storage": {},
        "model_cache_storage": {},
        "drive_required": False,
        "drive_mounted": False,
        "resume": None,
    }


@pytest.fixture
def tiny_chat_tokenizer():
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    characters = sorted(
        set(map(chr, range(32, 127)))
        | {"\n"}
        | set(map(chr, range(0xAC00, 0xD7A4)))
        | set(DISCLOSURE_QA_SYSTEM_INSTRUCTION + DISCLOSURE_QA_USER_TEMPLATE)
    )
    vocabulary = {
        token: index for index, token in enumerate([*TINY_SPECIAL_TOKENS, *characters])
    }
    backend = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(vocab=vocabulary, unk_token="<unk>")
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Split(
        tokenizers.Regex(r"[\s\S]"), behavior="isolated"
    )
    backend.decoder = tokenizers.decoders.Fuse()
    tiny_tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        pad_token="<|endoftext|>",
        eos_token="<|im_end|>",
    )
    tiny_tokenizer.add_tokens(
        ["<|im_start|>", "<think>", "</think>"], special_tokens=True
    )
    tiny_tokenizer.chat_template = TINY_CHAT_TEMPLATE
    return tiny_tokenizer


@pytest.fixture
def tiny_base_model_factory(tiny_chat_tokenizer):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    def build_tiny_base_model():
        torch.manual_seed(0)
        tiny_config = transformers.Qwen3Config(
            vocab_size=len(tiny_chat_tokenizer),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=2048,
            pad_token_id=tiny_chat_tokenizer.pad_token_id,
            eos_token_id=tiny_chat_tokenizer.eos_token_id,
        )
        return transformers.Qwen3ForCausalLM(tiny_config)

    return build_tiny_base_model


@pytest.fixture
def tiny_lora_model_factory(tiny_base_model_factory):
    peft = pytest.importorskip("peft")

    def build_tiny_lora_model():
        lora_config = peft.LoraConfig(
            r=2, lora_alpha=2, target_modules=["q_proj", "v_proj"], lora_dropout=0.0
        )
        return peft.get_peft_model(tiny_base_model_factory(), lora_config)

    return build_tiny_lora_model
