"""Domain models for video-scoped retrieval (deep retrieval within one video)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.domain.result import KISCandidate
from app.reranking.schemas import RerankMode
from app.retrieval.base import EngineTraceInfo
from app.telemetry.token_usage import TokenUsageSummary


class VideoRetrievalRequest(BaseModel):
    """Optional request body for video-scoped retrieval.

    Missing fields inherit from the parent QueryStateRecord's stored top-ks
    and rerank mode.
    """

    retrieval_top_k: int | None = None
    fusion_top_k: int | None = None
    rerank_top_k: int | None = None
    rerank_mode: RerankMode | None = None
    force_refresh: bool = False


class FusionTrace(BaseModel):
    """Trace of the RRF fusion step."""

    rrf_k: int = 60
    weights: dict[str, float] = Field(default_factory=lambda: {"default": 1.0})
    source_counts: dict[str, int] = Field(default_factory=dict)
    input_frames: int = 0
    output_frames: int = 0


class RerankTrace(BaseModel):
    """Trace of the reranking step."""

    mode: RerankMode = "text"
    model: str | None = None
    latency_ms: float = 0.0
    input_frames: int = 0
    output_frames: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost_usd: float | None = None


class CandidateCounts(BaseModel):
    """Candidate counts at each pipeline stage."""

    retrieved_by_engine: dict[str, int] = Field(default_factory=dict)
    fused_unique_frames: int = 0
    reranked_frames: int = 0


class VideoScopedTrace(BaseModel):
    """Full trace for one video-scoped retrieval run.

    Stored in the ``video_retrieval_runs`` table, separate from
    ``QueryStateRecord.engine_traces`` to avoid overwriting the global trace.
    """

    scope: Literal["video"] = "video"
    query_id: str
    video_id: str
    retrieval_config: dict[str, Any] = Field(default_factory=dict)
    cache_status: Literal["hit", "miss", "bypass"] = "miss"
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: datetime | None = None
    duration_ms: float = 0.0
    engine_traces: list[EngineTraceInfo] = Field(default_factory=list)
    fusion: FusionTrace = Field(default_factory=FusionTrace)
    rerank: RerankTrace = Field(default_factory=RerankTrace)
    candidate_counts: CandidateCounts = Field(default_factory=CandidateCounts)
    error: str | None = None
    # Local (deep-run only) token usage: reranker tokens are counted here and
    # in the response, never added to the parent query's global totals.

    # Local (deep-run only) token usage: reranker tokens are counted here and
    # in the response, never added to the parent query's global totals.
    token_usage: TokenUsageSummary | None = None


class VideoScopedResult(BaseModel):
    """Response for video-scoped retrieval."""

    query_id: str
    video_id: str
    scope: Literal["video"] = "video"
    cache_status: Literal["hit", "miss", "bypass"] = "miss"
    results: list[KISCandidate] = Field(default_factory=list)
    trace: VideoScopedTrace = Field(default_factory=VideoScopedTrace)
    # Video duration in seconds, used by the frontend to position results on a
    # timeline. Populated on cache miss; hit runs load it from the stored row.
    video_duration_seconds: float = 0.0
