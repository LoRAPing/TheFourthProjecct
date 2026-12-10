from kant4.model_client.transports import count_whitespace_tokens
from kant4.rag.prompting import (
    AnswerPromptTemplate,
    build_answer_messages,
    build_rendered_prompt_token_counter,
    render_chat_template,
)
from kant4.shared_model.types import ChatMessage
from tests.rag.prompting.test_answer_prompt import ITEMS, QUESTION

SAMPLE_TOKEN_COUNT = 123
CLARIFICATION_REPLY = "가나전자요"


def test_render_chat_template_wraps_each_turn_and_ends_with_generation_prompt() -> None:
    rendered = render_chat_template(
        [
            ChatMessage(role="system", content="규칙"),
            ChatMessage(role="user", content="질문"),
        ]
    )
    assert rendered == (
        "<|im_start|>system\n규칙<|im_end|>\n"
        "<|im_start|>user\n질문<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def test_render_chat_template_keeps_every_turn_of_a_clarified_conversation() -> None:
    messages = build_answer_messages(QUESTION, ITEMS, CLARIFICATION_REPLY)
    rendered = render_chat_template(messages)
    assert rendered.count("<|im_start|>") == len(messages) + 1
    for message in messages:
        assert f"<|im_start|>{message.role}\n{message.content}<|im_end|>\n" in rendered


def test_build_rendered_prompt_token_counter_counts_the_rendered_template() -> None:
    messages = build_answer_messages(QUESTION, ITEMS, CLARIFICATION_REPLY)
    count_prompt_tokens = build_rendered_prompt_token_counter(count_whitespace_tokens)
    assert count_prompt_tokens(messages) == count_whitespace_tokens(
        render_chat_template(messages)
    )


def test_build_model_input_from_messages_keeps_messages_and_token_count() -> None:
    template = AnswerPromptTemplate()
    messages = build_answer_messages(QUESTION, ITEMS, CLARIFICATION_REPLY)
    model_input = template.build_model_input_from_messages(
        messages, ITEMS, SAMPLE_TOKEN_COUNT
    )
    assert model_input.messages == messages
    assert model_input.token_count == SAMPLE_TOKEN_COUNT
    assert model_input == template.build_model_input(
        QUESTION, ITEMS, CLARIFICATION_REPLY
    ).model_copy(update={"token_count": SAMPLE_TOKEN_COUNT})
