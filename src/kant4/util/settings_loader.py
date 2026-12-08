import os
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import SecretStr

from kant4.util.environment import EnvironmentReader
from kant4.util.errors import SettingsError
from kant4.util.settings import (
    DEFAULT_API_PORT,
    DEFAULT_BASE_MODEL_NAME,
    DEFAULT_CACHE_TTL_SECONDS,
    DEFAULT_CHUNK_MAX_TOKENS,
    DEFAULT_CHUNK_TARGET_TOKENS,
    DEFAULT_COMPANY_DETECTION_THRESHOLD,
    DEFAULT_CONTEXT_MAX_INPUT_TOKENS,
    DEFAULT_CONTEXT_RESERVED_OUTPUT_TOKENS,
    DEFAULT_DATABASE_POOL_MAX,
    DEFAULT_DATABASE_TIMEOUT_SECONDS,
    DEFAULT_DECISION_MODEL_NAME,
    DEFAULT_DOCUMENTS_DIRECTORY,
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_EMBEDDING_DOCUMENT_PREFIX,
    DEFAULT_EMBEDDING_MAX_INPUT_TOKENS,
    DEFAULT_EMBEDDING_MODEL_NAME,
    DEFAULT_EMBEDDING_QUERY_PREFIX,
    DEFAULT_EVAL_JUDGE_ATTEMPTS,
    DEFAULT_EVAL_MAX_CONCURRENCY,
    DEFAULT_EVAL_MAX_TOKENS,
    DEFAULT_EVAL_MODEL_NAME,
    DEFAULT_EVAL_RAGAS_EXTRA,
    DEFAULT_EVAL_TIMEOUT_SECONDS,
    DEFAULT_INDEX_DIRECTORY,
    DEFAULT_INDEX_NAME,
    DEFAULT_INDEX_WAIT_SECONDS,
    DEFAULT_JUDGE_MODEL_NAME,
    DEFAULT_QDRANT_TIMEOUT_SECONDS,
    DEFAULT_REDIS_TIMEOUT_SECONDS,
    DEFAULT_RERANK_MAX_INPUT_TOKENS,
    DEFAULT_RERANK_MODEL_NAME,
    DEFAULT_RETRIEVAL_COUNT,
    DEFAULT_TIMEOUT_SECONDS,
    DEFAULT_TUNED_MODEL_NAME,
    MAX_PORT,
    MAX_RETRIEVAL_COUNT,
    MIN_CACHE_TTL_SECONDS,
    MIN_DATABASE_POOL_MAX,
    MIN_EVAL_JUDGE_ATTEMPTS,
    MIN_EVAL_MAX_CONCURRENCY,
    MIN_EVAL_MAX_TOKENS,
    MIN_PORT,
    MIN_RETRIEVAL_COUNT,
    ApiSettings,
    CacheSettings,
    ChatModelSettings,
    ChunkingSettings,
    ContextSettings,
    DecisionSettings,
    EmbeddingSettings,
    EvaluationSettings,
    GenerationSettings,
    IndexSettings,
    IndexStoreKind,
    LogLevel,
    ModelEndpointSettings,
    ObservabilitySettings,
    RagasExtraMetric,
    RerankSettings,
    RetrievalModeSetting,
    RetrievalSettings,
    SessionSettings,
    SessionStoreKind,
    Settings,
    TransportKind,
)

EMBEDDING_PREFIX = "EMBEDDING"
RERANK_PREFIX = "RERANK"
GENERATION_BASE_PREFIX = "GENERATION_BASE"
GENERATION_TUNED_PREFIX = "GENERATION_TUNED"
JUDGE_PREFIX = "JUDGE"
DECISION_PREFIX = "DECISION"
COMPANY_DETECTION_THRESHOLD_NAME = "COMPANY_DETECTION_THRESHOLD"
EMBEDDING_DIMENSION_NAME = "EMBEDDING_DIMENSION"
EMBEDDING_MAX_INPUT_TOKENS_NAME = "EMBEDDING_MAX_INPUT_TOKENS"
EMBEDDING_QUERY_PREFIX_NAME = "EMBEDDING_QUERY_PREFIX"
EMBEDDING_DOCUMENT_PREFIX_NAME = "EMBEDDING_DOCUMENT_PREFIX"
EMBEDDING_TOKENIZER_FILE_NAME = "EMBEDDING_TOKENIZER_FILE"
RERANK_MAX_INPUT_TOKENS_NAME = "RERANK_MAX_INPUT_TOKENS"
TUNED_BASE_MODEL_ID_NAME = "GENERATION_TUNED_BASE_MODEL_ID"
TUNED_ADAPTER_COMMIT_SHA_NAME = "GENERATION_TUNED_ADAPTER_COMMIT_SHA"
RETRIEVAL_COUNT_NAME = "RETRIEVAL_K"
RETRIEVAL_MODE_NAME = "RETRIEVAL_MODE"
RETRIEVAL_SCORE_THRESHOLD_NAME = "RETRIEVAL_SCORE_THRESHOLD"
CONTEXT_MAX_INPUT_TOKENS_NAME = "CONTEXT_MAX_INPUT_TOKENS"
CONTEXT_RESERVED_OUTPUT_TOKENS_NAME = "CONTEXT_RESERVED_OUTPUT_TOKENS"
CHUNK_TARGET_TOKENS_NAME = "CHUNK_TARGET_TOKENS"
CHUNK_MAX_TOKENS_NAME = "CHUNK_MAX_TOKENS"
TOKENIZER_FILE_NAME = "TOKENIZER_FILE"
INDEX_DIRECTORY_NAME = "INDEX_DIR"
INDEX_NAME_NAME = "INDEX_NAME"
DOCUMENTS_DIRECTORY_NAME = "DOCUMENTS_DIR"
INDEX_STORE_NAME = "INDEX_STORE"
QDRANT_URL_NAME = "QDRANT_URL"
QDRANT_TIMEOUT_SECONDS_NAME = "QDRANT_TIMEOUT_SECONDS"
INDEX_WAIT_SECONDS_NAME = "INDEX_WAIT_SECONDS"
MIN_WAIT_SECONDS = 0
SESSION_STORE_NAME = "SESSION_STORE"
DATABASE_URL_NAME = "DATABASE_URL"
DATABASE_TIMEOUT_SECONDS_NAME = "DATABASE_TIMEOUT_SECONDS"
DATABASE_POOL_MAX_NAME = "DATABASE_POOL_MAX"
REDIS_URL_NAME = "REDIS_URL"
CACHE_ENABLED_NAME = "CACHE_ENABLED"
CACHE_TTL_SECONDS_NAME = "CACHE_TTL_SECONDS"
SESSION_CACHE_ENABLED_NAME = "SESSION_CACHE_ENABLED"
SESSION_CACHE_TTL_SECONDS_NAME = "SESSION_CACHE_TTL_SECONDS"
REDIS_TIMEOUT_SECONDS_NAME = "REDIS_TIMEOUT_SECONDS"
API_PORT_NAME = "API_PORT"
LOG_LEVEL_NAME = "LOG_LEVEL"
MIN_TOKEN_LIMIT = 1
EVAL_MODEL_NAME = "EVAL_MODEL"
EVAL_TIMEOUT_SECONDS_NAME = "EVAL_TIMEOUT_S"
EVAL_MAX_CONCURRENCY_NAME = "EVAL_MAX_CONCURRENCY"
EVAL_MAX_TOKENS_NAME = "EVAL_MAX_TOKENS"
EVAL_JUDGE_ATTEMPTS_NAME = "EVAL_JUDGE_ATTEMPTS"
EVAL_RAGAS_EXTRA_NAME = "EVAL_RAGAS_EXTRA"
RAGAS_EXTRA_SEPARATOR = ","
DEFAULT_RAGAS_EXTRA_TEXT = RAGAS_EXTRA_SEPARATOR.join(
    sorted(metric.value for metric in DEFAULT_EVAL_RAGAS_EXTRA)
)


def load_endpoint_settings(
    reader: EnvironmentReader, prefix: str, default_model_name: str
) -> ModelEndpointSettings:
    transport = reader.read_enum(
        f"{prefix}_TRANSPORT", TransportKind, TransportKind.FAKE
    )
    base_url_name = f"{prefix}_BASE_URL"
    base_url = (
        reader.require_url(base_url_name)
        if transport is TransportKind.HTTP
        else reader.read_url(base_url_name)
    )
    return ModelEndpointSettings(
        transport=transport,
        base_url=base_url,
        model_name=reader.read_text(f"{prefix}_MODEL_NAME", default_model_name),
        timeout_seconds=reader.read_positive_float(
            f"{prefix}_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS
        ),
        api_token=reader.read_secret(f"{prefix}_API_TOKEN"),
    )


def require_http_api_token(endpoint: ModelEndpointSettings, prefix: str) -> None:
    if endpoint.transport is TransportKind.HTTP and endpoint.api_token is None:
        raise SettingsError(f"{prefix}_API_TOKEN", "값이 필요하다")


def check_endpoint_base_address(name: str, base_url: str | None) -> None:
    if base_url is None:
        return
    parts = urlsplit(base_url)
    if parts.scheme != "https":
        raise SettingsError(name, "https:// 로 시작하는 주소여야 한다")
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        raise SettingsError(name, "경로 · 쿼리 없이 Endpoint 기본 주소만 적는다")
    if parts.username is not None or parts.password is not None:
        raise SettingsError(name, "계정 정보 없이 Endpoint 기본 주소만 적는다")


def check_https_scheme(name: str, url: str | None) -> None:
    if url is not None and urlsplit(url).scheme != "https":
        raise SettingsError(name, "https:// 로 시작하는 주소여야 한다")


def load_embedding_endpoint_settings(
    reader: EnvironmentReader,
) -> ModelEndpointSettings:
    endpoint = load_endpoint_settings(
        reader, EMBEDDING_PREFIX, DEFAULT_EMBEDDING_MODEL_NAME
    )
    require_http_api_token(endpoint, EMBEDDING_PREFIX)
    return endpoint


def load_chat_endpoint_settings(
    reader: EnvironmentReader, prefix: str, default_model_name: str
) -> ModelEndpointSettings:
    endpoint = load_endpoint_settings(reader, prefix, default_model_name)
    if endpoint.transport is TransportKind.HTTP:
        check_endpoint_base_address(f"{prefix}_BASE_URL", endpoint.base_url)
    require_http_api_token(endpoint, prefix)
    return endpoint


def load_decision_settings(reader: EnvironmentReader) -> DecisionSettings:
    endpoint = load_endpoint_settings(
        reader, DECISION_PREFIX, DEFAULT_DECISION_MODEL_NAME
    )
    if endpoint.transport is TransportKind.HTTP:
        check_https_scheme(f"{DECISION_PREFIX}_BASE_URL", endpoint.base_url)
    require_http_api_token(endpoint, DECISION_PREFIX)
    return DecisionSettings(
        endpoint=endpoint,
        company_detection_threshold=reader.read_probability(
            COMPANY_DETECTION_THRESHOLD_NAME, DEFAULT_COMPANY_DETECTION_THRESHOLD
        ),
    )


def load_embedding_tokenizer_file(
    reader: EnvironmentReader, endpoint: ModelEndpointSettings
) -> Path | None:
    tokenizer_file = reader.read_optional_text(EMBEDDING_TOKENIZER_FILE_NAME)
    if tokenizer_file is None:
        if endpoint.transport is TransportKind.HTTP:
            raise SettingsError(EMBEDDING_TOKENIZER_FILE_NAME, "값이 필요하다")
        return None
    return Path(tokenizer_file)


def load_embedding_settings(reader: EnvironmentReader) -> EmbeddingSettings:
    endpoint = load_embedding_endpoint_settings(reader)
    return EmbeddingSettings(
        endpoint=endpoint,
        dimension=reader.read_int(
            EMBEDDING_DIMENSION_NAME, DEFAULT_EMBEDDING_DIMENSION, MIN_TOKEN_LIMIT
        ),
        max_input_tokens=reader.read_int(
            EMBEDDING_MAX_INPUT_TOKENS_NAME,
            DEFAULT_EMBEDDING_MAX_INPUT_TOKENS,
            MIN_TOKEN_LIMIT,
        ),
        query_prefix=reader.read_text_allowing_empty(
            EMBEDDING_QUERY_PREFIX_NAME, DEFAULT_EMBEDDING_QUERY_PREFIX
        ),
        document_prefix=reader.read_text_allowing_empty(
            EMBEDDING_DOCUMENT_PREFIX_NAME, DEFAULT_EMBEDDING_DOCUMENT_PREFIX
        ),
        tokenizer_file=load_embedding_tokenizer_file(reader, endpoint),
    )


def load_rerank_settings(reader: EnvironmentReader) -> RerankSettings:
    return RerankSettings(
        endpoint=load_endpoint_settings(
            reader, RERANK_PREFIX, DEFAULT_RERANK_MODEL_NAME
        ),
        max_input_tokens=reader.read_int(
            RERANK_MAX_INPUT_TOKENS_NAME,
            DEFAULT_RERANK_MAX_INPUT_TOKENS,
            MIN_TOKEN_LIMIT,
        ),
    )


def load_chat_model_settings(
    reader: EnvironmentReader, prefix: str, default_model_name: str
) -> ChatModelSettings:
    return ChatModelSettings(
        endpoint=load_chat_endpoint_settings(reader, prefix, default_model_name)
    )


def load_tuned_model_settings(reader: EnvironmentReader) -> ChatModelSettings:
    return ChatModelSettings(
        endpoint=load_chat_endpoint_settings(
            reader, GENERATION_TUNED_PREFIX, DEFAULT_TUNED_MODEL_NAME
        ),
        base_model_id=reader.read_optional_text(TUNED_BASE_MODEL_ID_NAME),
        adapter_commit_sha=reader.read_optional_text(TUNED_ADAPTER_COMMIT_SHA_NAME),
    )


def load_generation_settings(reader: EnvironmentReader) -> GenerationSettings:
    return GenerationSettings(
        base=load_chat_model_settings(
            reader, GENERATION_BASE_PREFIX, DEFAULT_BASE_MODEL_NAME
        ),
        tuned=load_tuned_model_settings(reader),
    )


def load_retrieval_settings(reader: EnvironmentReader) -> RetrievalSettings:
    return RetrievalSettings(
        default_count=reader.read_int(
            RETRIEVAL_COUNT_NAME,
            DEFAULT_RETRIEVAL_COUNT,
            MIN_RETRIEVAL_COUNT,
            MAX_RETRIEVAL_COUNT,
        ),
        default_mode=reader.read_enum(
            RETRIEVAL_MODE_NAME, RetrievalModeSetting, RetrievalModeSetting.HYBRID
        ),
        score_threshold=reader.read_optional_float(RETRIEVAL_SCORE_THRESHOLD_NAME),
    )


def load_context_settings(reader: EnvironmentReader) -> ContextSettings:
    max_input_tokens = reader.read_int(
        CONTEXT_MAX_INPUT_TOKENS_NAME,
        DEFAULT_CONTEXT_MAX_INPUT_TOKENS,
        MIN_TOKEN_LIMIT,
    )
    reserved_output_tokens = reader.read_int(
        CONTEXT_RESERVED_OUTPUT_TOKENS_NAME,
        DEFAULT_CONTEXT_RESERVED_OUTPUT_TOKENS,
        MIN_TOKEN_LIMIT,
    )
    if reserved_output_tokens >= max_input_tokens:
        raise SettingsError(
            CONTEXT_RESERVED_OUTPUT_TOKENS_NAME,
            f"{CONTEXT_MAX_INPUT_TOKENS_NAME} 보다 작아야 한다",
        )
    return ContextSettings(
        max_input_tokens=max_input_tokens, reserved_output_tokens=reserved_output_tokens
    )


def load_chunking_settings(reader: EnvironmentReader) -> ChunkingSettings:
    target_tokens = reader.read_int(
        CHUNK_TARGET_TOKENS_NAME, DEFAULT_CHUNK_TARGET_TOKENS, MIN_TOKEN_LIMIT
    )
    max_tokens = reader.read_int(
        CHUNK_MAX_TOKENS_NAME, DEFAULT_CHUNK_MAX_TOKENS, MIN_TOKEN_LIMIT
    )
    if target_tokens > max_tokens:
        raise SettingsError(
            CHUNK_TARGET_TOKENS_NAME, f"{CHUNK_MAX_TOKENS_NAME} 보다 클 수 없다"
        )
    tokenizer_file = reader.read_optional_text(TOKENIZER_FILE_NAME)
    return ChunkingSettings(
        target_tokens=target_tokens,
        max_tokens=max_tokens,
        tokenizer_file=None if tokenizer_file is None else Path(tokenizer_file),
    )


def load_index_settings(reader: EnvironmentReader) -> IndexSettings:
    store = reader.read_enum(INDEX_STORE_NAME, IndexStoreKind, IndexStoreKind.JSON)
    return IndexSettings(
        directory=Path(reader.read_text(INDEX_DIRECTORY_NAME, DEFAULT_INDEX_DIRECTORY)),
        name=reader.read_text(INDEX_NAME_NAME, DEFAULT_INDEX_NAME),
        documents_directory=Path(
            reader.read_text(DOCUMENTS_DIRECTORY_NAME, DEFAULT_DOCUMENTS_DIRECTORY)
        ),
        store=store,
        qdrant_url=(
            reader.require_url(QDRANT_URL_NAME)
            if store is IndexStoreKind.QDRANT
            else reader.read_url(QDRANT_URL_NAME)
        ),
        qdrant_timeout_seconds=reader.read_positive_float(
            QDRANT_TIMEOUT_SECONDS_NAME, DEFAULT_QDRANT_TIMEOUT_SECONDS
        ),
        wait_seconds=reader.read_int(
            INDEX_WAIT_SECONDS_NAME, DEFAULT_INDEX_WAIT_SECONDS, MIN_WAIT_SECONDS
        ),
    )


def load_session_settings(reader: EnvironmentReader) -> SessionSettings:
    store = reader.read_enum(
        SESSION_STORE_NAME, SessionStoreKind, SessionStoreKind.NONE
    )
    return SessionSettings(
        store=store,
        database_url=(
            reader.require_postgres_url(DATABASE_URL_NAME)
            if store is SessionStoreKind.POSTGRES
            else reader.read_postgres_url(DATABASE_URL_NAME)
        ),
        database_timeout_seconds=reader.read_positive_float(
            DATABASE_TIMEOUT_SECONDS_NAME, DEFAULT_DATABASE_TIMEOUT_SECONDS
        ),
        database_pool_max=reader.read_int(
            DATABASE_POOL_MAX_NAME, DEFAULT_DATABASE_POOL_MAX, MIN_DATABASE_POOL_MAX
        ),
    )


def load_cache_settings(reader: EnvironmentReader) -> CacheSettings:
    answer_cache_enabled = reader.read_bool(CACHE_ENABLED_NAME, default=False)
    session_cache_enabled = reader.read_bool(SESSION_CACHE_ENABLED_NAME, default=False)
    return CacheSettings(
        redis_url=(
            reader.require_redis_url(REDIS_URL_NAME)
            if answer_cache_enabled or session_cache_enabled
            else reader.read_redis_url(REDIS_URL_NAME)
        ),
        answer_cache_enabled=answer_cache_enabled,
        answer_cache_ttl_seconds=reader.read_int(
            CACHE_TTL_SECONDS_NAME, DEFAULT_CACHE_TTL_SECONDS, MIN_CACHE_TTL_SECONDS
        ),
        session_cache_enabled=session_cache_enabled,
        session_cache_ttl_seconds=reader.read_int(
            SESSION_CACHE_TTL_SECONDS_NAME,
            DEFAULT_CACHE_TTL_SECONDS,
            MIN_CACHE_TTL_SECONDS,
        ),
        redis_timeout_seconds=reader.read_positive_float(
            REDIS_TIMEOUT_SECONDS_NAME, DEFAULT_REDIS_TIMEOUT_SECONDS
        ),
    )


def read_langfuse_secret(
    reader: EnvironmentReader, name: str, enabled: bool
) -> SecretStr | None:
    return reader.require_secret(name) if enabled else reader.read_secret(name)


def load_observability_settings(reader: EnvironmentReader) -> ObservabilitySettings:
    enabled = reader.read_bool("LANGFUSE_ENABLED", default=False)
    host_name = "LANGFUSE_HOST"
    return ObservabilitySettings(
        enabled=enabled,
        public_key=read_langfuse_secret(reader, "LANGFUSE_PUBLIC_KEY", enabled),
        secret_key=read_langfuse_secret(reader, "LANGFUSE_SECRET_KEY", enabled),
        host=reader.require_url(host_name) if enabled else reader.read_url(host_name),
    )


def load_api_settings(reader: EnvironmentReader) -> ApiSettings:
    return ApiSettings(
        port=reader.read_int(API_PORT_NAME, DEFAULT_API_PORT, MIN_PORT, MAX_PORT)
    )


def load_settings(environ: Mapping[str, str] | None = None) -> Settings:
    reader = EnvironmentReader(os.environ if environ is None else environ)
    return Settings(
        embedding=load_embedding_settings(reader),
        rerank=load_rerank_settings(reader),
        generation=load_generation_settings(reader),
        judge=load_chat_model_settings(reader, JUDGE_PREFIX, DEFAULT_JUDGE_MODEL_NAME),
        decision=load_decision_settings(reader),
        retrieval=load_retrieval_settings(reader),
        context=load_context_settings(reader),
        chunking=load_chunking_settings(reader),
        index=load_index_settings(reader),
        session=load_session_settings(reader),
        cache=load_cache_settings(reader),
        observability=load_observability_settings(reader),
        api=load_api_settings(reader),
        log_level=reader.read_enum(LOG_LEVEL_NAME, LogLevel, LogLevel.INFO),
    )


def parse_ragas_extra_metric(name: str, raw_metric: str) -> RagasExtraMetric:
    for metric in RagasExtraMetric:
        if metric.value == raw_metric.lower():
            return metric
    allowed_values = ", ".join(metric.value for metric in RagasExtraMetric)
    raise SettingsError(name, f"허용 값: {allowed_values}")


def read_ragas_extra_metrics(reader: EnvironmentReader) -> frozenset[RagasExtraMetric]:
    raw_text = reader.read_text_allowing_empty(
        EVAL_RAGAS_EXTRA_NAME, DEFAULT_RAGAS_EXTRA_TEXT
    )
    raw_metrics = [
        raw_metric.strip()
        for raw_metric in raw_text.split(RAGAS_EXTRA_SEPARATOR)
        if raw_metric.strip()
    ]
    return frozenset(
        parse_ragas_extra_metric(EVAL_RAGAS_EXTRA_NAME, raw_metric)
        for raw_metric in raw_metrics
    )


def load_evaluation_settings(
    environ: Mapping[str, str] | None = None,
) -> EvaluationSettings:
    reader = EnvironmentReader(os.environ if environ is None else environ)
    return EvaluationSettings(
        model_name=reader.read_text(EVAL_MODEL_NAME, DEFAULT_EVAL_MODEL_NAME),
        timeout_seconds=reader.read_positive_float(
            EVAL_TIMEOUT_SECONDS_NAME, DEFAULT_EVAL_TIMEOUT_SECONDS
        ),
        max_concurrency=reader.read_int(
            EVAL_MAX_CONCURRENCY_NAME,
            DEFAULT_EVAL_MAX_CONCURRENCY,
            MIN_EVAL_MAX_CONCURRENCY,
        ),
        max_tokens=reader.read_int(
            EVAL_MAX_TOKENS_NAME, DEFAULT_EVAL_MAX_TOKENS, MIN_EVAL_MAX_TOKENS
        ),
        judge_attempts=reader.read_int(
            EVAL_JUDGE_ATTEMPTS_NAME,
            DEFAULT_EVAL_JUDGE_ATTEMPTS,
            MIN_EVAL_JUDGE_ATTEMPTS,
        ),
        ragas_extra=read_ragas_extra_metrics(reader),
    )
