from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_ENV: str = "dev"

    OPENAI_API_KEY: str | None = None
    OPENAI_MODEL_QUERY: str = "gpt-5.4-mini"
    OPENAI_MODEL_RERANK: str = "gpt-5.4-mini"
    OPENAI_MODEL_QA: str = "gpt-5.4-mini"

    REDIS_URL: str = "redis://localhost:6379/0"
    ELASTICSEARCH_URL: str = "http://localhost:9200"

    VISUAL_INDEX_PATH: str = "./data/indexes/visual.faiss"
    VISUAL_METADATA_PATH: str = "./data/indexes/visual_metadata.json"

    QUERY_REVIEW_ENABLED: bool = False
    ENHANCEMENT_REVIEW_ENABLED: bool = False

    VLM_RERANK_ENABLED: bool = True
    VLM_RERANK_TOP_K: int = 10

    GOOGLE_IMAGE_SEARCH_ENABLED: bool = False

    # SigLIP Remote Embedding API
    SIGLIP_EMBED_BASE_URL: str | None = None
    SIGLIP_EMBED_API_TOKEN: str | None = None
    SIGLIP_EMBED_MODEL: str = "siglip"
    SIGLIP_VECTOR_SIZE: int = 1152

    # Qdrant Vector Database
    QDRANT_URL: str | None = None
    QDRANT_API_KEY: str | None = None
    QDRANT_COLLECTION: str = "siglip2_vector"

    KEYFRAME_CACHE_DIR: str = "./data/keyframe_cache"
    KEYFRAME_CACHE_MAX_BYTES: int = 5_000_000_000
    KEYFRAME_VIDEO_HEIGHT: int = 240
    KEYFRAME_EXTRACT_CONCURRENCY: int = 2
    FFMPEG_PATH: str = "ffmpeg"
    KEYFRAME_EXTRACT_TIMEOUT_SECONDS: int = 120

    # Azure AI Foundry Query Enhancement
    AZURE_FOUNDRY_ENDPOINT: str | None = None
    AZURE_FOUNDRY_API_KEY: str | None = None
    AZURE_FOUNDRY_DEPLOYMENT: str = "gpt-5-nano"
    AZURE_QUERY_ENHANCEMENT_ENABLED: bool = True

    @field_validator("SIGLIP_VECTOR_SIZE")
    @classmethod
    def validate_vector_size(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("SIGLIP_VECTOR_SIZE must be greater than 0")
        return v

    @field_validator("SIGLIP_EMBED_BASE_URL", "QDRANT_URL", "AZURE_FOUNDRY_ENDPOINT")
    @classmethod
    def normalize_url(cls, v: str | None) -> str | None:
        if v:
            return v.rstrip("/")
        return v

    @property
    def is_visual_retrieval_configured(self) -> bool:
        return bool(self.SIGLIP_EMBED_BASE_URL and self.QDRANT_URL)

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


settings = Settings()
