from typing import Any

from pydantic import BaseModel, Field

from app.telemetry.token_usage import TokenUsage


class QueryTelemetryTrace(BaseModel):
    """Full telemetry trace recording step latencies, token counts, and cost."""

    query_id: str
    trace_id: str
    latency_ms: dict[str, float] = Field(default_factory=dict)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    metadata: dict[str, Any] = Field(default_factory=dict)
