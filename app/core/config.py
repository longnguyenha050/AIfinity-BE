from typing import Literal

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_ENV: str = "dev"
    CORS_ORIGINS: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://192.168.1.147:3000",
        "http://192.168.1.147:5173",
        "http://192.168.1.147:8000",
        "*",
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
    ASR_ELASTICSEARCH_INDEX: str = "asr-extract"
    ELASTICSEARCH_INDEX_VI: str | None = None
    ELASTICSEARCH_INDEX_EN: str = "extracts-en"
    ELASTICSEARCH_API_KEY: str | None = None
    ELASTICSEARCH_USERNAME: str | None = None
    ELASTICSEARCH_PASSWORD: str | None = None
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
    QUERY_UNDERSTANDING_MODE: Literal["single", "parallel"] = "single"
    QUERY_UNDERSTANDING_PARALLEL_SHADOW: bool = False
    QUERY_UNDERSTANDING_SIGLIP_TIMEOUT_SECONDS: float = 5.0
    QUERY_UNDERSTANDING_QWEN_TIMEOUT_SECONDS: float = 5.0
    QUERY_UNDERSTANDING_ES_TIMEOUT_SECONDS: float = 8.0
    QUERY_UNDERSTANDING_SIGLIP_MAX_TOKENS: int = 64
    QUERY_UNDERSTANDING_QWEN_MAX_TOKENS: int = 96
    QUERY_UNDERSTANDING_ES_MAX_TOKENS: int = 384

    # Reranking Orchestration Settings: 'off' | 'text' | 'vlm' | 'hybrid'
    RERANK_MODE: Literal["off", "text", "vlm", "hybrid"] = "off"

    # --- Text LLM Reranker Settings ---
    TEXT_RERANK_TOP_K: int = 100
    # Only this many highest-RRF candidates are serialized into one LLM
    # prompt. The remaining candidates stay in the output pool with RRF
    # fallback scores, allowing Top-100 submission generation safely.
    TEXT_RERANK_CONTEXT_TOP_K: int = 30
    TEXT_RERANK_WEIGHT: float = 0.6
    TEXT_RERANK_TIMEOUT_SECONDS: float = 8.0
    TEXT_RERANK_MAX_COMPLETION_TOKENS: int = 512
    TEXT_RERANK_MAX_CANDIDATE_CHARS: int = 2400
    TEXT_RERANK_REASONING_EFFORT: str = "none"

    # Legacy backward-compatibility aliases
    LLM_RERANK_ENABLED: bool = True
    LLM_RERANK_TOP_K: int = 100
    LLM_RERANK_CONTEXT_TOP_K: int = 30
    LLM_RERANK_WEIGHT: float = 0.6
    LLM_RERANK_TIMEOUT_SECONDS: float = 8.0
    LLM_RERANK_MAX_COMPLETION_TOKENS: int = 512
    LLM_RERANK_MAX_CANDIDATE_CHARS: int = 2400
    LLM_RERANK_REASONING_EFFORT: str = "none"

    # --- VLM Visual Reranker Settings ---
    VLM_RERANK_TOP_K: int = 100
    VLM_RERANK_BATCH_SIZE: int = 20
    VLM_RERANK_CONCURRENCY: int = 5
    VLM_RERANK_WEIGHT: float = 0.6
    VLM_RERANK_TIMEOUT_SECONDS: float = 15.0
    VLM_RERANK_MAX_COMPLETION_TOKENS: int = 512
    VLM_RERANK_MAX_RETRIES: int = 1
    VLM_RERANK_IMAGE_DETAIL: Literal["low", "high"] = "low"
    VLM_RERANK_DEPLOYMENT: str = "gpt-5.6-luna"
    VLM_RERANK_REASONING_EFFORT: str = "none"

    # --- Hybrid Reranker Settings ---
    HYBRID_REQUIRE_TEXT_SUCCESS: bool = False
    EMBED_REQUEST_TIMEOUT_SECONDS: float = 15.0
    RETRIEVAL_ENGINE_TIMEOUT_SECONDS: float = 15.0

    # Background keepalive ping interval (seconds).  Set 0 to disable.
    # Keeps Qdrant HNSW pages, embedding model, and ES connections warm.
    KEEPALIVE_INTERVAL_SECONDS: float = 15.0

    # Shared remote embedding API (models selected per retrieval path)
    EMBED_BASE_URL: str | None = None
    SIGLIP_EMBED_API_TOKEN: str | None = None
    SIGLIP_EMBED_MODEL: str = "siglip"
    SIGLIP_VECTOR_SIZE: int = 1152
    # Development-only deterministic encoder for exercising Qdrant without a
    # remote embedding service. Do not use it for semantic-quality evaluation.
    SIGLIP_FAKE_ENABLED: bool = False

    # Image-Only Search Settings
    IMAGE_SEARCH_MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024
    IMAGE_SEARCH_ALLOWED_MIME_TYPES: tuple[str, ...] = (
        "image/jpeg",
        "image/png",
        "image/webp",
    )
    IMAGE_SEARCH_MAX_PIXELS: int = 40_000_000
    IMAGE_SEARCH_MAX_LONG_EDGE: int = 2048
    IMAGE_SEARCH_DEFAULT_VISUAL_TOP_K: int = 100
    IMAGE_SEARCH_DEFAULT_RESULT_TOP_K: int = 50
    IMAGE_SEARCH_ENRICH_FROM_ES: bool = False
    IMAGE_EMBED_PATH: str = "/embed/image"

    # Qdrant Vector Database
    QDRANT_URL: str | None = None
    QDRANT_API_KEY: str | None = None
    QDRANT_VERIFY_SSL: bool = True
    QDRANT_COLLECTION: str = "embeddings"
    QDRANT_COLLECTION_VI: str | None = None
    QDRANT_COLLECTION_EN: str = "embeddings-en"
    QDRANT_RETRIEVAL_ENABLED: bool = True
    QDRANT_REQUEST_TIMEOUT_SECONDS: float = 6.0
    QDRANT_TRANSIENT_RETRIES: int = 2
    # Qdrant's default HNSW search breadth can miss true nearest neighbours
    # on this mixed named-vector collection when top_k is small. 512 restored
    # exact-search recall in the production collection without exact-scan cost.
    QDRANT_HNSW_EF: int = 128
    CAPTION_EMBED_MODEL: str = "qwen"
    CAPTION_VECTOR_SIZE: int = 1024
    QWEN_QUERY_INSTRUCTION: str = (
        "Given a scene description, retrieve video frames that visually match the description"
    )
    CAPTION_VECTOR_RETRIEVAL_ENABLED: bool = False
    CAPTION_FAKE_ENABLED: bool = False

    ENGINE_FALLBACK_TO_MOCK: bool = False
    # Deprecated compatibility switch. Retrieval is now always governed by
    # ParsedQuery.search_strategy, including the approved Review plan.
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
    AZURE_FOUNDRY_DEPLOYMENT: str = "gpt-5.6-luna"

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

    @model_validator(mode="after")
    def sync_rerank_settings(self) -> "Settings":
        """Ensure backward compatibility with legacy LLM_RERANK_* flags with strict new config precedence."""
        if not self.LLM_RERANK_ENABLED and self.RERANK_MODE == "text":
            object.__setattr__(self, "RERANK_MODE", "off")

        if self.LLM_RERANK_TOP_K != 100 and self.TEXT_RERANK_TOP_K == 100:
            object.__setattr__(self, "TEXT_RERANK_TOP_K", self.LLM_RERANK_TOP_K)
        if (
            self.LLM_RERANK_CONTEXT_TOP_K != 30
            and self.TEXT_RERANK_CONTEXT_TOP_K == 30
        ):
            object.__setattr__(
                self, "TEXT_RERANK_CONTEXT_TOP_K", self.LLM_RERANK_CONTEXT_TOP_K
            )
        if self.LLM_RERANK_WEIGHT != 0.6 and self.TEXT_RERANK_WEIGHT == 0.6:
            object.__setattr__(self, "TEXT_RERANK_WEIGHT", self.LLM_RERANK_WEIGHT)
        if (
            self.LLM_RERANK_TIMEOUT_SECONDS != 8.0
            and self.TEXT_RERANK_TIMEOUT_SECONDS == 8.0
        ):
            object.__setattr__(
                self, "TEXT_RERANK_TIMEOUT_SECONDS", self.LLM_RERANK_TIMEOUT_SECONDS
            )
        if (
            self.LLM_RERANK_MAX_COMPLETION_TOKENS != 512
            and self.TEXT_RERANK_MAX_COMPLETION_TOKENS == 512
        ):
            object.__setattr__(
                self,
                "TEXT_RERANK_MAX_COMPLETION_TOKENS",
                self.LLM_RERANK_MAX_COMPLETION_TOKENS,
            )
        if (
            self.LLM_RERANK_MAX_CANDIDATE_CHARS != 2400
            and self.TEXT_RERANK_MAX_CANDIDATE_CHARS == 2400
        ):
            object.__setattr__(
                self,
                "TEXT_RERANK_MAX_CANDIDATE_CHARS",
                self.LLM_RERANK_MAX_CANDIDATE_CHARS,
            )
        if (
            self.LLM_RERANK_REASONING_EFFORT != "none"
            and self.TEXT_RERANK_REASONING_EFFORT == "none"
        ):
            object.__setattr__(
                self,
                "TEXT_RERANK_REASONING_EFFORT",
                self.LLM_RERANK_REASONING_EFFORT,
            )
        return self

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

    def es_index_for(self, language: str) -> str:
        if language == "en":
            return self.ELASTICSEARCH_INDEX_EN
        return self.ELASTICSEARCH_INDEX_VI or self.ELASTICSEARCH_INDEX

    def qdrant_collection_for(self, language: str) -> str:
        if language == "en":
            return self.QDRANT_COLLECTION_EN
        return self.QDRANT_COLLECTION_VI or self.QDRANT_COLLECTION

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


settings = Settings()
