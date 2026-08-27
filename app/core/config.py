from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_ENV: str = "dev"
    CORS_ORIGINS: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]
    STATE_DATABASE_PATH: str = "./data/aic_state.db"
    QUERY_STATE_TTL_SECONDS: int = 86_400
    QUERY_UNDERSTANDING_TIMEOUT_SECONDS: float = 10.0
    QUERY_UNDERSTANDING_MAX_RETRIES: int = 1
    QUERY_UNDERSTANDING_MAX_COMPLETION_TOKENS: int = 512
    QUERY_UNDERSTANDING_VERBOSITY: str = "low"
    # Decomposition is a constrained extraction task.  Avoid reasoning-token
    # overhead so it remains fast and leaves its completion budget for JSON.
    QUERY_UNDERSTANDING_REASONING_EFFORT: str = "none"
    # Development may use deterministic mock decomposition. Production should
    # fall back to raw retrieval instead so mock output is never mislabeled.
    QUERY_UNDERSTANDING_ALLOW_MOCK_FALLBACK: bool = True
    ELASTICSEARCH_URL: str = "http://localhost:9200"
    ELASTICSEARCH_INDEX: str = "extracts"
    ELASTICSEARCH_API_KEY: str | None = None
    ES_RETRIEVAL_ENABLED: bool = True
    # `_msearch` reduces round-trips but the current remote ES/Cloudflare path
    # can queue one large request longer than parallel small searches. Keep it
    # opt-in until the upstream service is benchmarked stable.
    ES_MSEARCH_ENABLED: bool = False
    ES_REQUEST_TIMEOUT_SECONDS: float = 6.0
    ES_TRANSIENT_RETRIES: int = 1

    # Cloudflare Access Security Headers
    CF_ACCESS_CLIENT_ID: str | None = None
    CF_ACCESS_CLIENT_SECRET: str | None = None
    # When disabled, retrieval deliberately bypasses LLM query decomposition
    # and sends the user's raw query to every live retrieval source.
    QUERY_UNDERSTANDING_ENABLED: bool = True

    # Text-only reranking over ES extracts. Scores are combined as
    # 0.4 * normalized RRF + 0.6 * LLM relevance by default.
    LLM_RERANK_ENABLED: bool = True
    LLM_RERANK_TOP_K: int = 20
    LLM_RERANK_WEIGHT: float = 0.6
    LLM_RERANK_TIMEOUT_SECONDS: float = 8.0
    LLM_RERANK_MAX_COMPLETION_TOKENS: int = 512
    # Reranking is a high-volume scoring task.  Disable reasoning tokens to
    # keep the response bounded and favour low latency.
    LLM_RERANK_REASONING_EFFORT: str = "none"
    EMBED_REQUEST_TIMEOUT_SECONDS: float = 15.0
    RETRIEVAL_ENGINE_TIMEOUT_SECONDS: float = 15.0

    # Shared remote embedding API (models selected per retrieval path)
    EMBED_BASE_URL: str | None = None
    SIGLIP_EMBED_API_TOKEN: str | None = None
    SIGLIP_EMBED_MODEL: str = "siglip"
    SIGLIP_VECTOR_SIZE: int = 1152
    # Development-only deterministic encoder for exercising Qdrant without a
    # remote embedding service. Do not use it for semantic-quality evaluation.
    SIGLIP_FAKE_ENABLED: bool = False

    # Qdrant Vector Database
    QDRANT_URL: str | None = None
    QDRANT_API_KEY: str | None = None
    QDRANT_COLLECTION: str = "embeddings"
    QDRANT_COLLECTION_VI: str | None = None
    QDRANT_COLLECTION_EN: str = "embeddings-en"
    QDRANT_COLLECTION_VI: str | None = None
    QDRANT_RETRIEVAL_ENABLED: bool = True
    QDRANT_REQUEST_TIMEOUT_SECONDS: float = 6.0
    QDRANT_TRANSIENT_RETRIES: int = 2
    # HNSW search breadth. 128 keeps cold-start search fast (20-50ms with the
    # /points/search endpoint); the small recall loss is recovered downstream
    # by RRF fusion + rerankers.
    QDRANT_HNSW_EF: int = 128
    # Background keepalive warm-up interval (seconds). Keeps Qdrant HNSW
    # pages, the embedding model, and ES connections warm. Set 0 to disable.
    KEEPALIVE_INTERVAL_SECONDS: float = 15.0
    # HNSW search breadth. 128 keeps cold-start search fast (20-50ms with the
    # /points/search endpoint); the small recall loss is recovered downstream
    # by RRF fusion + rerankers.
    QDRANT_HNSW_EF: int = 128
    # Background keepalive warm-up interval (seconds). Keeps Qdrant HNSW
    # pages, the embedding model, and ES connections warm. Set 0 to disable.
    KEEPALIVE_INTERVAL_SECONDS: float = 15.0
    CAPTION_EMBED_MODEL: str = "qwen"
    CAPTION_VECTOR_SIZE: int = 1024
    CAPTION_VECTOR_RETRIEVAL_ENABLED: bool = False
    CAPTION_FAKE_ENABLED: bool = False

    ENGINE_FALLBACK_TO_MOCK: bool = False
    # Run all live retrieval sources (visual, caption, OCR, object) for each
    # query. ASR remains excluded until a live ASR source exists.
    FULL_RETRIEVAL_ENABLED: bool = False
    KEYFRAME_LOCAL_ROOT: str = "./data/keyframe_compressed_webp"
    KEYFRAME_SERVE_LOCAL: bool = True
    KEYFRAME_VIDEO_HEIGHT: int = 240
    KEYFRAME_EXTRACT_CONCURRENCY: int = 2
    FFMPEG_PATH: str = "ffmpeg"
    KEYFRAME_EXTRACT_TIMEOUT_SECONDS: int = 120

    # Shared Azure AI Foundry deployment for Query Understanding, reranking,
    # and QA. Keeping one provider avoids partially configured workflows.
    AZURE_FOUNDRY_ENDPOINT: str | None = None
    AZURE_FOUNDRY_API_KEY: str | None = None
    AZURE_FOUNDRY_DEPLOYMENT: str = "gpt-5-nano"

    @field_validator("SIGLIP_VECTOR_SIZE")
    @classmethod
    def validate_vector_size(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("SIGLIP_VECTOR_SIZE must be greater than 0")
        return v

    @field_validator(
        "EMBED_BASE_URL", "QDRANT_URL", "ELASTICSEARCH_URL", "AZURE_FOUNDRY_ENDPOINT"
    )
    @classmethod
    def normalize_url(cls, v: str | None) -> str | None:
        if v:
            return v.rstrip("/")
        return v

    @property
    def is_es_configured(self) -> bool:
        return bool(self.ELASTICSEARCH_URL and self.ES_RETRIEVAL_ENABLED)

    @property
    def is_visual_retrieval_configured(self) -> bool:
        return bool(
            self.QDRANT_URL and (self.EMBED_BASE_URL or self.SIGLIP_FAKE_ENABLED)
        )

    @property
    def is_caption_vector_configured(self) -> bool:
        return bool(
            self.QDRANT_URL
            and self.CAPTION_VECTOR_RETRIEVAL_ENABLED
            and (self.EMBED_BASE_URL or self.CAPTION_FAKE_ENABLED)
        )

    def qdrant_collection_for(self, language: str) -> str:
        if language == "en":
            return self.QDRANT_COLLECTION_EN
        return self.QDRANT_COLLECTION_VI or self.QDRANT_COLLECTION

    def qdrant_collection_for(self, language: str) -> str:
        if language == "en":
            return self.QDRANT_COLLECTION_EN
        return self.QDRANT_COLLECTION_VI or self.QDRANT_COLLECTION

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


settings = Settings()
