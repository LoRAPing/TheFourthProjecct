from enum import StrEnum
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_EMBEDDING_MODEL_NAME = "fake-embedding"
DEFAULT_EMBEDDING_DIMENSION = 64
DEFAULT_EMBEDDING_MAX_INPUT_TOKENS = 512
DEFAULT_EMBEDDING_QUERY_PREFIX = "query: "
DEFAULT_EMBEDDING_DOCUMENT_PREFIX = "passage: "
DEFAULT_RERANK_MODEL_NAME = "fake-rerank"
DEFAULT_RERANK_MAX_INPUT_TOKENS = 512
DEFAULT_BASE_MODEL_NAME = "fake-base"
DEFAULT_TUNED_MODEL_NAME = "fake-tuned"
DEFAULT_JUDGE_MODEL_NAME = "fake-judge"
DEFAULT_DECISION_MODEL_NAME = "typesafe/jev-1.14"
DEFAULT_COMPANY_DETECTION_THRESHOLD = 0.5
MIN_PROBABILITY = 0.0
MAX_PROBABILITY = 1.0
DEFAULT_RETRIEVAL_COUNT = 5
MIN_RETRIEVAL_COUNT = 1
MAX_RETRIEVAL_COUNT = 50
DEFAULT_CONTEXT_MAX_INPUT_TOKENS = 4096
DEFAULT_CONTEXT_RESERVED_OUTPUT_TOKENS = 512
DEFAULT_CHUNK_TARGET_TOKENS = 400
DEFAULT_CHUNK_MAX_TOKENS = 512
DEFAULT_INDEX_DIRECTORY = ".index"
DEFAULT_INDEX_NAME = "default"
DEFAULT_DOCUMENTS_DIRECTORY = "data/raw"
DEFAULT_QDRANT_TIMEOUT_SECONDS = 10.0
DEFAULT_INDEX_WAIT_SECONDS = 0
DEFAULT_DATABASE_TIMEOUT_SECONDS = 2.0
DEFAULT_DATABASE_POOL_MAX = 4
MIN_DATABASE_POOL_MAX = 1
DEFAULT_CACHE_TTL_SECONDS = 3600
DEFAULT_REDIS_TIMEOUT_SECONDS = 0.5
MIN_CACHE_TTL_SECONDS = 1
DEFAULT_API_PORT = 8000
MIN_PORT = 1
MAX_PORT = 65535
DEFAULT_EVAL_MODEL_NAME = "gpt-6-luna"
DEFAULT_EVAL_TIMEOUT_SECONDS = 60.0
DEFAULT_EVAL_MAX_CONCURRENCY = 4
DEFAULT_EVAL_MAX_TOKENS = 2048
DEFAULT_EVAL_JUDGE_ATTEMPTS = 2
MIN_EVAL_MAX_CONCURRENCY = 1
MIN_EVAL_MAX_TOKENS = 256
MIN_EVAL_JUDGE_ATTEMPTS = 1


class SettingsModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TransportKind(StrEnum):
    FAKE = "fake"
    HTTP = "http"
    LOCAL = "local"
    OPENAI = "openai"


class IndexStoreKind(StrEnum):
    JSON = "json"
    QDRANT = "qdrant"


class SessionStoreKind(StrEnum):
    NONE = "none"
    POSTGRES = "postgres"


class RetrievalModeSetting(StrEnum):
    NAIVE = "naive"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


class LogLevel(StrEnum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


class ModelEndpointSettings(SettingsModel):
    transport: TransportKind = TransportKind.FAKE
    base_url: str | None = None
    model_name: str = Field(min_length=1)
    timeout_seconds: float = Field(default=DEFAULT_TIMEOUT_SECONDS, gt=0)
    api_token: SecretStr | None = None


def build_default_endpoint_settings(model_name: str) -> ModelEndpointSettings:
    return ModelEndpointSettings(model_name=model_name)


class EmbeddingSettings(SettingsModel):
    endpoint: ModelEndpointSettings = Field(
        default_factory=lambda: build_default_endpoint_settings(
            DEFAULT_EMBEDDING_MODEL_NAME
        )
    )
    dimension: int = Field(default=DEFAULT_EMBEDDING_DIMENSION, ge=1)
    max_input_tokens: int = Field(default=DEFAULT_EMBEDDING_MAX_INPUT_TOKENS, ge=1)
    query_prefix: str = DEFAULT_EMBEDDING_QUERY_PREFIX
    document_prefix: str = DEFAULT_EMBEDDING_DOCUMENT_PREFIX
    tokenizer_file: Path | None = None


class RerankSettings(SettingsModel):
    endpoint: ModelEndpointSettings = Field(
        default_factory=lambda: build_default_endpoint_settings(
            DEFAULT_RERANK_MODEL_NAME
        )
    )
    max_input_tokens: int = Field(default=DEFAULT_RERANK_MAX_INPUT_TOKENS, ge=1)


class ChatModelSettings(SettingsModel):
    endpoint: ModelEndpointSettings
    base_model_id: str | None = None
    adapter_commit_sha: str | None = None


def build_default_chat_model_settings(model_name: str) -> ChatModelSettings:
    return ChatModelSettings(endpoint=build_default_endpoint_settings(model_name))


class GenerationSettings(SettingsModel):
    base: ChatModelSettings = Field(
        default_factory=lambda: build_default_chat_model_settings(
            DEFAULT_BASE_MODEL_NAME
        )
    )
    tuned: ChatModelSettings = Field(
        default_factory=lambda: build_default_chat_model_settings(
            DEFAULT_TUNED_MODEL_NAME
        )
    )


class DecisionSettings(SettingsModel):
    endpoint: ModelEndpointSettings = Field(
        default_factory=lambda: build_default_endpoint_settings(
            DEFAULT_DECISION_MODEL_NAME
        )
    )
    company_detection_threshold: float = Field(
        default=DEFAULT_COMPANY_DETECTION_THRESHOLD,
        ge=MIN_PROBABILITY,
        le=MAX_PROBABILITY,
    )


class RetrievalSettings(SettingsModel):
    default_count: int = Field(
        default=DEFAULT_RETRIEVAL_COUNT,
        ge=MIN_RETRIEVAL_COUNT,
        le=MAX_RETRIEVAL_COUNT,
    )
    default_mode: RetrievalModeSetting = RetrievalModeSetting.HYBRID
    score_threshold: float | None = None


class ContextSettings(SettingsModel):
    max_input_tokens: int = Field(default=DEFAULT_CONTEXT_MAX_INPUT_TOKENS, ge=1)
    reserved_output_tokens: int = Field(
        default=DEFAULT_CONTEXT_RESERVED_OUTPUT_TOKENS, ge=1
    )

    @model_validator(mode="after")
    def check_reserved_output_below_input_limit(self) -> Self:
        if self.reserved_output_tokens >= self.max_input_tokens:
            raise ValueError("출력 확보 토큰은 입력 상한보다 작아야 한다")
        return self


class ChunkingSettings(SettingsModel):
    target_tokens: int = Field(default=DEFAULT_CHUNK_TARGET_TOKENS, ge=1)
    max_tokens: int = Field(default=DEFAULT_CHUNK_MAX_TOKENS, ge=1)
    tokenizer_file: Path | None = None

    @model_validator(mode="after")
    def check_target_within_max(self) -> Self:
        if self.target_tokens > self.max_tokens:
            raise ValueError("청크 목표 토큰은 청크 한도보다 클 수 없다")
        return self


class IndexSettings(SettingsModel):
    directory: Path = Path(DEFAULT_INDEX_DIRECTORY)
    name: str = Field(default=DEFAULT_INDEX_NAME, min_length=1)
    documents_directory: Path = Path(DEFAULT_DOCUMENTS_DIRECTORY)
    store: IndexStoreKind = IndexStoreKind.JSON
    qdrant_url: str | None = None
    qdrant_timeout_seconds: float = Field(default=DEFAULT_QDRANT_TIMEOUT_SECONDS, gt=0)
    wait_seconds: int = Field(default=DEFAULT_INDEX_WAIT_SECONDS, ge=0)


class SessionSettings(SettingsModel):
    store: SessionStoreKind = SessionStoreKind.NONE
    database_url: SecretStr | None = None
    database_timeout_seconds: float = Field(
        default=DEFAULT_DATABASE_TIMEOUT_SECONDS, gt=0
    )
    database_pool_max: int = Field(
        default=DEFAULT_DATABASE_POOL_MAX, ge=MIN_DATABASE_POOL_MAX
    )


class CacheSettings(SettingsModel):
    redis_url: SecretStr | None = None
    answer_cache_enabled: bool = False
    answer_cache_ttl_seconds: int = Field(
        default=DEFAULT_CACHE_TTL_SECONDS, ge=MIN_CACHE_TTL_SECONDS
    )
    session_cache_enabled: bool = False
    session_cache_ttl_seconds: int = Field(
        default=DEFAULT_CACHE_TTL_SECONDS, ge=MIN_CACHE_TTL_SECONDS
    )
    redis_timeout_seconds: float = Field(default=DEFAULT_REDIS_TIMEOUT_SECONDS, gt=0)


class ObservabilitySettings(SettingsModel):
    enabled: bool = False
    public_key: SecretStr | None = None
    secret_key: SecretStr | None = None
    host: str | None = None


class ApiSettings(SettingsModel):
    port: int = Field(default=DEFAULT_API_PORT, ge=MIN_PORT, le=MAX_PORT)


class RagasExtraMetric(StrEnum):
    ANSWER_RELEVANCY = "answer_relevancy"
    CONTEXT_RECALL = "context_recall"
    CONTEXT_PRECISION = "context_precision"


DEFAULT_EVAL_RAGAS_EXTRA = frozenset({RagasExtraMetric.ANSWER_RELEVANCY})


class EvaluationSettings(SettingsModel):
    model_name: str = Field(default=DEFAULT_EVAL_MODEL_NAME, min_length=1)
    timeout_seconds: float = Field(default=DEFAULT_EVAL_TIMEOUT_SECONDS, gt=0)
    max_concurrency: int = Field(
        default=DEFAULT_EVAL_MAX_CONCURRENCY, ge=MIN_EVAL_MAX_CONCURRENCY
    )
    max_tokens: int = Field(default=DEFAULT_EVAL_MAX_TOKENS, ge=MIN_EVAL_MAX_TOKENS)
    judge_attempts: int = Field(
        default=DEFAULT_EVAL_JUDGE_ATTEMPTS, ge=MIN_EVAL_JUDGE_ATTEMPTS
    )
    ragas_extra: frozenset[RagasExtraMetric] = DEFAULT_EVAL_RAGAS_EXTRA


class Settings(SettingsModel):
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    rerank: RerankSettings = Field(default_factory=RerankSettings)
    generation: GenerationSettings = Field(default_factory=GenerationSettings)
    judge: ChatModelSettings = Field(
        default_factory=lambda: build_default_chat_model_settings(
            DEFAULT_JUDGE_MODEL_NAME
        )
    )
    decision: DecisionSettings = Field(default_factory=DecisionSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    context: ContextSettings = Field(default_factory=ContextSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    index: IndexSettings = Field(default_factory=IndexSettings)
    session: SessionSettings = Field(default_factory=SessionSettings)
    cache: CacheSettings = Field(default_factory=CacheSettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)
    api: ApiSettings = Field(default_factory=ApiSettings)
    log_level: LogLevel = LogLevel.INFO
