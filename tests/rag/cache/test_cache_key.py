import unicodedata
from dataclasses import replace

import pytest

from kant4.rag.cache import (
    ANSWER_KEY_PREFIX,
    AnswerCacheScope,
    abbreviate_cache_key,
    build_answer_cache_key,
    normalize_question,
)
from kant4.shared_model.types import RetrievalMode
from tests.rag.builders import SAMPLE_QUESTION
from tests.rag.cache.builders import build_other_scopes, build_scope

SHA256_HEX_LENGTH = 64
DIGEST_LENGTH = 8


def build_default_key() -> str:
    return build_answer_cache_key(build_scope(), SAMPLE_QUESTION, None)


def test_same_input_gives_the_same_key() -> None:
    assert build_default_key() == build_default_key()


def test_key_has_the_prefix_and_a_sha256_digest() -> None:
    key = build_default_key()
    assert key.startswith(ANSWER_KEY_PREFIX)
    assert len(key.removeprefix(ANSWER_KEY_PREFIX)) == SHA256_HEX_LENGTH


def test_key_does_not_contain_the_question() -> None:
    assert SAMPLE_QUESTION not in build_default_key()


@pytest.mark.parametrize("scope_name", sorted(build_other_scopes()))
def test_changing_one_scope_value_changes_the_key(scope_name: str) -> None:
    other_scope = build_other_scopes()[scope_name]
    assert build_answer_cache_key(other_scope, SAMPLE_QUESTION, None) != (
        build_default_key()
    )


def build_rerank_key(scope: AnswerCacheScope) -> str:
    return build_answer_cache_key(scope, SAMPLE_QUESTION, RetrievalMode.HYBRID_RERANK)


def test_same_reranker_setting_gives_the_same_rerank_key() -> None:
    assert build_rerank_key(build_scope()) == build_rerank_key(replace(build_scope()))


def test_changing_the_reranker_transport_changes_the_rerank_key() -> None:
    local_scope = replace(build_scope(), reranker_transport="local")
    assert build_rerank_key(local_scope) != build_rerank_key(build_scope())


def test_changing_the_reranker_model_changes_the_rerank_key() -> None:
    other_scope = replace(build_scope(), reranker_id="reranker-2")
    assert build_rerank_key(other_scope) != build_rerank_key(build_scope())


@pytest.mark.parametrize("mode", [RetrievalMode.NAIVE, RetrievalMode.HYBRID])
def test_reranker_setting_does_not_change_keys_of_modes_without_rerank(
    mode: RetrievalMode,
) -> None:
    other_scope = replace(
        build_scope(), reranker_transport="local", reranker_id="reranker-2"
    )
    assert build_answer_cache_key(
        other_scope, SAMPLE_QUESTION, mode
    ) == build_answer_cache_key(build_scope(), SAMPLE_QUESTION, mode)


def test_changing_the_question_changes_the_key() -> None:
    assert build_answer_cache_key(build_scope(), "다른 질문", None) != (
        build_default_key()
    )


def test_changing_the_requested_mode_changes_the_key() -> None:
    naive_key = build_answer_cache_key(
        build_scope(), SAMPLE_QUESTION, RetrievalMode.NAIVE
    )
    hybrid_key = build_answer_cache_key(
        build_scope(), SAMPLE_QUESTION, RetrievalMode.HYBRID
    )
    assert naive_key != hybrid_key


def test_omitted_mode_is_the_same_as_asking_for_the_default_mode() -> None:
    explicit_key = build_answer_cache_key(
        build_scope(), SAMPLE_QUESTION, RetrievalMode.HYBRID
    )
    assert explicit_key == build_default_key()


def test_surrounding_whitespace_does_not_change_the_key() -> None:
    padded_key = build_answer_cache_key(build_scope(), f"  {SAMPLE_QUESTION}\n", None)
    assert padded_key == build_default_key()


def test_unicode_composition_does_not_change_the_key() -> None:
    decomposed_question = unicodedata.normalize("NFD", SAMPLE_QUESTION)
    assert decomposed_question != SAMPLE_QUESTION
    decomposed_key = build_answer_cache_key(build_scope(), decomposed_question, None)
    assert decomposed_key == build_default_key()


def test_normalize_question_strips_and_composes() -> None:
    decomposed_question = unicodedata.normalize("NFD", "  가나  ")
    assert normalize_question(decomposed_question) == "가나"


def test_abbreviate_cache_key_keeps_only_the_start_of_the_digest() -> None:
    key = build_default_key()
    digest = abbreviate_cache_key(key)
    assert len(digest) == DIGEST_LENGTH
    assert key.removeprefix(ANSWER_KEY_PREFIX).startswith(digest)


def test_pending_question_changes_the_key() -> None:
    plain_key = build_answer_cache_key(build_scope(), SAMPLE_QUESTION, None)
    follow_up_key = build_answer_cache_key(
        build_scope(), SAMPLE_QUESTION, None, "매출액은 얼마인가요?"
    )
    assert follow_up_key != plain_key


def test_different_pending_questions_give_different_keys() -> None:
    first_key = build_answer_cache_key(
        build_scope(), SAMPLE_QUESTION, None, "질문 하나"
    )
    second_key = build_answer_cache_key(build_scope(), SAMPLE_QUESTION, None, "질문 둘")
    assert first_key != second_key


def test_pending_question_is_normalized_like_the_question() -> None:
    composed = unicodedata.normalize("NFD", "  질문 하나 ")
    assert build_answer_cache_key(
        build_scope(), SAMPLE_QUESTION, None, composed
    ) == build_answer_cache_key(build_scope(), SAMPLE_QUESTION, None, "질문 하나")


def test_combined_text_as_single_question_differs_from_follow_up_key() -> None:
    follow_up_key = build_answer_cache_key(
        build_scope(), "삼성전자요", None, "매출액은 얼마인가요?"
    )
    single_key = build_answer_cache_key(
        build_scope(), "매출액은 얼마인가요? 삼성전자요", None
    )
    assert follow_up_key != single_key
