from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema

from app.core.constants import (
    DEFAULT_TOP_K_FUSION,
    DEFAULT_TOP_K_QA,
    DEFAULT_TOP_K_RERANK,
    DEFAULT_TOP_K_RETRIEVAL,
)
from app.domain.enums import TaskType

Language = Literal["vi", "en"]


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    language: Language = "vi"
    mode: Literal["auto", "review"] = "auto"
    task_type: TaskType | Literal["auto"] | None = None
    # Per-query reranker selection. None keeps the server default from settings.
    rerank_mode: Literal["off", "text", "vlm", "hybrid"] | None = None
    retrieval_top_k: int | None = Field(default=None, ge=1, le=500)
    fusion_top_k: int | None = Field(default=None, ge=1, le=200)
    rerank_top_k: int | None = Field(default=None, ge=1, le=100)
    vlm_rerank_top_k: int | None = Field(default=None, ge=1, le=100)
    qa_top_k: int | None = Field(default=None, ge=1, le=20)
    # Backward compatibility aliases
    top_k: int | None = Field(default=None, ge=1, le=500)
    visual_top_k: int | None = Field(default=None, ge=1, le=500)
    caption_top_k: int | None = Field(default=None, ge=1, le=500)
    ocr_top_k: int | None = Field(default=None, ge=1, le=500)
    object_top_k: int | None = Field(default=None, ge=1, le=500)

    def get_engine_top_ks(self) -> dict[str, int]:
        """Return independent candidate limits for each live retrieval source."""
        fallback = self.retrieval_top_k or self.top_k or DEFAULT_TOP_K_RETRIEVAL
        return {
            "visual": self.visual_top_k or fallback,
            "caption": self.caption_top_k or fallback,
            "ocr": self.ocr_top_k or fallback,
            "object": self.object_top_k or fallback,
        }

    def get_effective_top_ks(self) -> tuple[int, int, int, int]:
        """Return (retrieval_top_k, fusion_top_k, rerank_top_k, qa_top_k) with defaults and monotonicity guarantees."""
        retrieval = max(self.get_engine_top_ks().values())
        fusion = min(retrieval, self.fusion_top_k or DEFAULT_TOP_K_FUSION)
        rerank = min(fusion, self.rerank_top_k or DEFAULT_TOP_K_RERANK)
        qa = min(rerank, self.qa_top_k or DEFAULT_TOP_K_QA)
        return (retrieval, fusion, rerank, qa)


class SearchStrategy(BaseModel):
    visual: bool = True
    caption: bool = True
    ocr: bool = False
    asr: bool = False
    object: bool = False


class EventQuery(BaseModel):
    """One visible event in a KIS query, kept small enough for parallel retrieval."""

    event_id: str
    order: int = Field(ge=0, le=2)
    raw_event: str
    siglip_query: str = ""
    qwen_query: str = ""
    caption_caption_queries: list[str] = Field(default_factory=list)
    caption_scene_queries: list[str] = Field(default_factory=list)
    caption_actions: list[str] = Field(default_factory=list)
    caption_relations: list[str] = Field(default_factory=list)
    caption_unique_clues: list[str] = Field(default_factory=list)
    ocr_queries: list[str] = Field(default_factory=list)
    object_queries: list[str] = Field(default_factory=list)
    is_anchor: bool = False


class ParsedQuery(BaseModel):
    raw_query: str
    language: Language = "vi"
    task_type: TaskType
    retrieval_query: str
    # Rewritten content only. The Qwen encoder adds its Instruct/Query wrapper
    # immediately before generating a query vector.
    siglip_embedding_query: str = ""
    qwen_embedding_query: str = ""
    question: str | None = None
    # Caption/OCR values preserve Vietnamese. Object labels are English
    # canonical labels, matching the production object.objects_list index.
    # The source field `caption.caption` is one complete description string.
    # We retain a one-item list at the API boundary for backward compatibility
    # with the common query-list handling used by the other extract fields.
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
    event_queries: list[EventQuery] = Field(default_factory=list, max_length=3)
    search_strategy: SearchStrategy = Field(default_factory=SearchStrategy)
    need_external_image: bool = False
    confidence: float = 1.0
    # Set by QueryUnderstandingService so retrieval can distinguish an LLM
    # decomposition from an offline/error fallback.
    understanding_source: Literal[
        "llm", "mock", "raw_fallback", "disabled", "unknown"
    ] = "unknown"
    # Provider and deployment that produced the parsed fields. Set only for a
    # successful live LLM parse so runtime telemetry can distinguish it from a fallback.
    understanding_model: str | None = None
    understanding_fallback_reason: str | None = None
    # Runtime-only telemetry. Excluding it from the LLM response schema keeps
    # ParsedQuery compatible with providers that require strict JSON Schema.
    understanding_branch_metrics: SkipJsonSchema[dict[str, Any]] = Field(
        default_factory=dict
    )


class RetrievalPlanEngine(BaseModel):
    id: str
    enabled: bool
    available: bool
    channels: list[str] = Field(default_factory=list)
    unavailable_reason: str | None = None


class RetrievalPlanField(BaseModel):
    key: str
    label: str
    value_type: Literal["text", "list"]
    engine_id: str | None = None
    task_types: list[TaskType] = Field(default_factory=list)


class RetrievalPlanDescriptor(BaseModel):
    """Backend-owned contract used by the review UI; no retrieval metadata is inferred client-side."""

    engines: list[RetrievalPlanEngine] = Field(default_factory=list)
    fields: list[RetrievalPlanField] = Field(default_factory=list)
    available_fields: list[RetrievalPlanField] = Field(default_factory=list)


class OOVEntity(BaseModel):
    name: str
    type: str
    needs_external_visual_reference: bool = True
