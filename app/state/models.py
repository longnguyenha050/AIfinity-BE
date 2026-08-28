from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.domain.enums import QueryState, TaskType
from app.domain.query import Language, ParsedQuery, RetrievalPlanDescriptor
from app.domain.result import KISResult, QAResult, TRAKEResult
from app.image_search.schemas import InputImageMetadata
from app.telemetry.token_usage import TokenUsageSummary


class QueryStateRecord(BaseModel):
    query_id: str
    raw_query: str
    language: Language = "vi"
    mode: Literal["auto", "review"] = "auto"
    task_type: TaskType | str | None = None
    rerank_mode: Literal["off", "text", "vlm", "hybrid"] | None = None
    state: QueryState = QueryState.CREATED
    input_type: Literal["text", "image"] = "text"
    input_image: InputImageMetadata | None = None

    retrieval_top_k: int | None = None
    visual_top_k: int | None = None
    caption_top_k: int | None = None
    ocr_top_k: int | None = None
    object_top_k: int | None = None
    fusion_top_k: int | None = None
    rerank_top_k: int | None = None
    vlm_rerank_top_k: int | None = None
    qa_top_k: int | None = None

    parsed_query: ParsedQuery | None = None
    retrieval_plan_descriptor: RetrievalPlanDescriptor | None = None
    query_understanding_latency_ms: float | None = None
    # Retrieval-workflow timing. Starts only after QU/review transitions into
    # SEARCHING, so manual review time is not counted as search latency.
    search_started_at: datetime | None = None
    search_completed_at: datetime | None = None
    search_duration_ms: float | None = None
    engine_traces: list[dict[str, Any]] = Field(default_factory=list)
    token_usage: TokenUsageSummary | None = None
    workflow_result: KISResult | QAResult | TRAKEResult | None = None
    # tells the UI whether it can fetch Result Cards for the selected record.
    has_workflow_result: bool = False
    execution_claimed: bool = False
    version: int = 1
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    audit_log: list[dict[str, Any]] = Field(default_factory=list)
