import hashlib
import json
import unicodedata
from dataclasses import dataclass

from kant4.shared_model.types import GenConfig, ModelRef, RetrievalMode

ANSWER_KEY_PREFIX = "kant4:answer:"
ENTRY_VERSION = 1
KEY_DIGEST_LENGTH = 8
RERANKER_NOT_USED = "none"
PENDING_QUESTION_KEY = "pending_question"

type KeyPartValue = str | int


@dataclass(frozen=True)
class AnswerCacheScope:
    index_name: str
    embedder_id: str
    index_fingerprint: str
    reranker_transport: str
    reranker_id: str
    retrieval_count: int
    default_retrieval_mode: RetrievalMode
    prompt_version: str
    model_ref: ModelRef
    gen_config: GenConfig
    context_max_input_tokens: int
    context_reserved_output_tokens: int
    context_counter_name: str


def normalize_question(question: str) -> str:
    return unicodedata.normalize("NFC", question.strip())


def build_key_parts(
    scope: AnswerCacheScope,
    question: str,
    retrieval_mode: RetrievalMode | None,
    pending_question: str | None = None,
) -> dict[str, KeyPartValue]:
    effective_mode = retrieval_mode or scope.default_retrieval_mode
    uses_reranker = effective_mode is RetrievalMode.HYBRID_RERANK
    key_parts: dict[str, KeyPartValue] = {
        "entry_version": ENTRY_VERSION,
        "question": normalize_question(question),
        "retrieval_mode": effective_mode.value,
        "retrieval_count": scope.retrieval_count,
        "index_name": scope.index_name,
        "embedder_id": scope.embedder_id,
        "index_fingerprint": scope.index_fingerprint,
        "reranker_transport": (
            scope.reranker_transport if uses_reranker else RERANKER_NOT_USED
        ),
        "reranker_id": scope.reranker_id if uses_reranker else RERANKER_NOT_USED,
        "prompt_version": scope.prompt_version,
        "model_ref": scope.model_ref.model_dump_json(),
        "gen_config": scope.gen_config.model_dump_json(),
        "context_max_input_tokens": scope.context_max_input_tokens,
        "context_reserved_output_tokens": scope.context_reserved_output_tokens,
        "context_counter_name": scope.context_counter_name,
    }
    if pending_question is not None:
        key_parts[PENDING_QUESTION_KEY] = normalize_question(pending_question)
    return key_parts


def build_answer_cache_key(
    scope: AnswerCacheScope,
    question: str,
    retrieval_mode: RetrievalMode | None,
    pending_question: str | None = None,
) -> str:
    serialized_parts = json.dumps(
        build_key_parts(scope, question, retrieval_mode, pending_question),
        ensure_ascii=False,
        sort_keys=True,
    )
    digest = hashlib.sha256(serialized_parts.encode("utf-8")).hexdigest()
    return f"{ANSWER_KEY_PREFIX}{digest}"


def abbreviate_cache_key(key: str) -> str:
    return key.removeprefix(ANSWER_KEY_PREFIX)[:KEY_DIGEST_LENGTH]
