from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.domain.enums import TaskType


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    mode: Literal["auto", "review"] = "auto"
    task_type: TaskType | Literal["auto"] | None = None
    retrieval_top_k: int | None = Field(default=None, ge=1, le=500)
    fusion_top_k: int | None = Field(default=None, ge=1, le=200)
    rerank_top_k: int | None = Field(default=None, ge=1, le=50)
    qa_top_k: int | None = Field(default=None, ge=1, le=20)
    # Backward compatibility aliases
    top_k: int | None = Field(default=None, ge=1, le=500)
    visual_top_k: int | None = Field(default=None, ge=1, le=500)

    def get_effective_top_ks(self) -> tuple[int, int, int, int]:
        """Return (retrieval_top_k, fusion_top_k, rerank_top_k, qa_top_k) with defaults and monotonicity guarantees."""
        retrieval = self.retrieval_top_k or self.visual_top_k or self.top_k or 50
        fusion = min(retrieval, self.fusion_top_k or 50)
        rerank = min(fusion, self.rerank_top_k or 20)
        qa = min(rerank, self.qa_top_k or 3)
        return (retrieval, fusion, rerank, qa)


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
    # Caption/OCR values preserve Vietnamese. Object labels are English
    # canonical labels, matching the production object.objects_list index.
    caption_caption_queries: list[str] = Field(default_factory=list)
    caption_scene_queries: list[str] = Field(default_factory=list)
    caption_actions: list[str] = Field(default_factory=list)
    caption_relations: list[str] = Field(default_factory=list)
    caption_unique_clues: list[str] = Field(default_factory=list)
    ocr_queries: list[str] = Field(default_factory=list)
    # Each item is one complete English object label/phrase (for example "grape basket"),
    # queried independently against object.objects_list.
    object_queries: list[str] = Field(default_factory=list)
    events: list[str] = Field(default_factory=list)
    search_strategy: SearchStrategy = Field(default_factory=SearchStrategy)
    need_external_image: bool = False
    confidence: float = 1.0
    # Set by QueryUnderstandingService so retrieval can distinguish an LLM
    # decomposition from an offline/error fallback.
    understanding_source: Literal[
        "llm", "mock", "raw_fallback", "disabled", "unknown"
    ] = "unknown"
    understanding_fallback_reason: str | None = None


class OOVEntity(BaseModel):
    name: str
    type: str
    needs_external_visual_reference: bool = True
