from collections.abc import Callable, Sequence

from kant4.shared_model.types import ChatMessage

TURN_START = "<|im_start|>"
TURN_END = "<|im_end|>"
GENERATION_PROMPT = f"{TURN_START}assistant\n<think>\n\n</think>\n\n"


def render_chat_template(messages: Sequence[ChatMessage]) -> str:
    rendered_turns = "".join(
        f"{TURN_START}{message.role}\n{message.content}{TURN_END}\n"
        for message in messages
    )
    return f"{rendered_turns}{GENERATION_PROMPT}"


def build_rendered_prompt_token_counter(
    count_text_tokens: Callable[[str], int],
) -> Callable[[Sequence[ChatMessage]], int]:
    def count_rendered_prompt_tokens(messages: Sequence[ChatMessage]) -> int:
        return count_text_tokens(render_chat_template(messages))

    return count_rendered_prompt_tokens
