from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from app.domain.enums import TaskType

ESFieldName = Literal[
    "caption.caption",
    "caption.scene",
    "caption.actions",
    "caption.relations",
    "caption.unique_clues",
    "ocr.ocr_concat",
    "object.objects_list",
]


class EmbeddingRewrite(BaseModel):
    query: str = Field(min_length=1)

    @field_validator("query")
    @classmethod
    def normalize_query(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Embedding query cannot be empty")
        return normalized


class ESFieldQuery(BaseModel):
    field: ESFieldName
    values: list[str] = Field(min_length=1)

    @field_validator("values")
    @classmethod
    def normalize_values(cls, values: list[str]) -> list[str]:
        normalized = list(
            dict.fromkeys(value.strip() for value in values if value.strip())
        )
        if not normalized:
            raise ValueError("ES field query must contain at least one value")
        return normalized


class EventQueryPlan(BaseModel):
    event_id: str = Field(min_length=1)
    order: int = Field(ge=0, le=2)
    raw_event: str = Field(min_length=1)
    siglip_query: str = Field(min_length=1)
    qwen_query: str = Field(min_length=1)
    fields: list[ESFieldQuery] = Field(default_factory=list)
    is_anchor: bool = False


class EventSegment(BaseModel):
    event_id: str = Field(min_length=1)
    order: int = Field(ge=0, le=2)
    raw_event: str = Field(min_length=1)
    is_anchor: bool = False


class EventDecomposition(BaseModel):
    events: list[EventSegment] = Field(min_length=1, max_length=3)


class EventESPlan(BaseModel):
    """Sparse Elasticsearch fields for one already-segmented KIS event."""

    fields: list[ESFieldQuery] = Field(default_factory=list)


class ESQueryPlan(BaseModel):
    task_type: TaskType
    fields: list[ESFieldQuery] = Field(default_factory=list)
    question: str | None = None
    events: list[str] = Field(default_factory=list)
    event_queries: list[EventQueryPlan] = Field(default_factory=list, max_length=3)
    requested_modalities: list[Literal["asr"]] = Field(default_factory=list)
    need_external_image: bool = False
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("question")
    @classmethod
    def normalize_question(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip() or None

    @field_validator("events")
    @classmethod
    def normalize_events(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(value.strip() for value in values if value.strip()))


class BranchMetric(BaseModel):
    status: Literal["success", "error", "disabled"]
    latency_ms: float = 0.0
    attempts: int = 0
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    error: str | None = None


class BranchResult(BaseModel):
    value: Any = None
    metric: BranchMetric
