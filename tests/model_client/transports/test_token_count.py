from kant4.model_client.transports import count_whitespace_tokens

THREE_WORD_TEXT = "배송  지연\t보상"
THREE_WORD_COUNT = 3


def test_count_whitespace_tokens_counts_whitespace_separated_words() -> None:
    assert count_whitespace_tokens(THREE_WORD_TEXT) == THREE_WORD_COUNT


def test_count_whitespace_tokens_returns_zero_for_blank_text() -> None:
    assert count_whitespace_tokens("   ") == 0
