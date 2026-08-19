from typing import Any, Literal

from pydantic import BaseModel, Field


class SearchInput(BaseModel):
    retrieval_query: str
    query_mode: Literal["raw", "understood"] = "raw"
    query_understanding_fallback: bool = False
    query_understanding_fallback_reason: str | None = None
    visual_queries: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    ocr_queries: list[str] = Field(default_factory=list)
    object_queries: list[str] = Field(default_factory=list)
    asr_keywords: list[str] = Field(default_factory=list)
    semantic_queries: list[str] = Field(default_factory=list)
    # LLM-decomposed textual intents mapped to the matching ES extract fields.
    caption_caption_queries: list[str] = Field(default_factory=list)
    caption_scene_queries: list[str] = Field(default_factory=list)
    caption_actions: list[str] = Field(default_factory=list)
    caption_relations: list[str] = Field(default_factory=list)
    caption_unique_clues: list[str] = Field(default_factory=list)
    metadata_filter: dict[str, Any] = Field(default_factory=dict)
