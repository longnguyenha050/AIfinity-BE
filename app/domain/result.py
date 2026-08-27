from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.domain.enums import TaskType
from app.telemetry.token_usage import TokenUsageSummary


class KISCandidate(BaseModel):
    video_id: str
    frame_id: int
    score: float
    fused_score: float | None = None
    rrf_normalized_score: float | None = None
    llm_score: float | None = None
    text_llm_score: float | None = None
    text_rerank_score: float | None = None
    vlm_score: float | None = None
    rerank_mode: str | None = None
    rerank_score: float | None = None
    evidence: list[str] = Field(default_factory=list)
    timestamp: float | None = None
    watch_url: str | None = None
    keyframe_index: int | None = None
    image_path: str | None = None
    thumbnail_url: str | None = None
    source: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    # Video-local rank in a video-scoped run (1..N); None for global runs where
    # rank is implicit by list position.
    rank: int | None = None


class KISResult(BaseModel):
    task_type: Literal[TaskType.KIS] = TaskType.KIS
    query_id: str | None = None
    results: list[KISCandidate] = Field(default_factory=list)
    token_usage: TokenUsageSummary | None = None

class QAResult(BaseModel):
    task_type: Literal[TaskType.QA] = TaskType.QA
    query_id: str | None = None
    video_id: str
    frame_id: int
    answer: str
    confidence: float
    evidence_mode: str | None = None  # "visual" or "text_only"
    timestamp: float | None = None
    watch_url: str | None = None
    keyframe_index: int | None = None
    image_url: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    token_usage: TokenUsageSummary | None = None

class TRAKEResult(BaseModel):
    task_type: Literal[TaskType.TRAKE] = TaskType.TRAKE
    query_id: str | None = None
    video_id: str
    frame_ids: list[int] = Field(default_factory=list)
    token_usage: TokenUsageSummary | None = None
