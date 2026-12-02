import re
from dataclasses import dataclass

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
        conversation: list[dict[str, str]],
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


@dataclass(frozen=True)
class FakeRepoInfo:
    private: bool | None


@dataclass(frozen=True)
class FakeBranch:
    name: str


@dataclass(frozen=True)
class FakeRepoRefs:
    branches: list[FakeBranch]


@dataclass(frozen=True)
class FakeCommit:
    oid: str
