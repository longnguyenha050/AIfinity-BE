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

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


settings = Settings()
