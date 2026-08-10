from typing import Literal

from pydantic import BaseModel, Field

from app.domain.enums import TaskType


class QueryRequest(BaseModel):
    query: str
    mode: Literal["auto", "review"] = "auto"


class SearchStrategy(BaseModel):
    visual: bool = True
    caption: bool = True
    ocr: bool = False
    asr: bool = False
    object: bool = False


class ParsedQuery(BaseModel):
    raw_query: str
    task_type: TaskType
    retrieval_query: str
    question: str | None = None
    sub_queries: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    attributes: list[str] = Field(default_factory=list)
    actions: list[str] = Field(default_factory=list)
    spatial_relations: list[str] = Field(default_factory=list)
    temporal_relations: list[str] = Field(default_factory=list)
    events: list[str] = Field(default_factory=list)
    search_strategy: SearchStrategy = Field(default_factory=SearchStrategy)
    need_vlm_rerank: bool = False
    need_external_image: bool = False
    confidence: float = 1.0


class EnhancedQuery(BaseModel):
    semantic_queries: list[str] = Field(default_factory=list)
    visual_queries: list[str] = Field(default_factory=list)
    keyword_queries: list[str] = Field(default_factory=list)
    ocr_keywords: list[str] = Field(default_factory=list)
    asr_keywords: list[str] = Field(default_factory=list)
    object_keywords: list[str] = Field(default_factory=list)
    external_images: list[str] = Field(default_factory=list)


class OOVEntity(BaseModel):
    name: str
    type: str
    needs_external_visual_reference: bool = True
