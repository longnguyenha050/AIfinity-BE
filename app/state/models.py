from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.domain.enums import QueryState, TaskType
from app.domain.query import ParsedQuery


class QueryStateRecord(BaseModel):
    query_id: str
    raw_query: str
    mode: Literal["auto", "review"] = "auto"
    task_type: TaskType | str | None = None
    state: QueryState = QueryState.CREATED

    retrieval_top_k: int | None = None
    fusion_top_k: int | None = None
    rerank_top_k: int | None = None
    qa_top_k: int | None = None

    parsed_query: ParsedQuery | None = None
    query_understanding_latency_ms: float | None = None
    # Retrieval-workflow timing. Starts only after QU/review transitions into
    # SEARCHING, so manual review time is not counted as search latency.
    search_started_at: datetime | None = None
    search_completed_at: datetime | None = None
    search_duration_ms: float | None = None
    engine_traces: list[dict[str, Any]] = Field(default_factory=list)
    version: int = 1
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    audit_log: list[dict[str, Any]] = Field(default_factory=list)
