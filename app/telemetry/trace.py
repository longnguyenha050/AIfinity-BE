from typing import Any

from pydantic import BaseModel, Field

from app.domain.enums import QueryState
from app.telemetry.token_usage import TokenUsage


def terminal_query_state(engine_traces: list[dict[str, Any]]) -> QueryState:
    """Expose successful-but-degraded workflows instead of hiding engine failures."""
    if any(
        trace.get("retrieval_mode") in {"error", "fallback", "fake"}
        for trace in engine_traces
    ):
        return QueryState.COMPLETED_WITH_ERRORS
    return QueryState.COMPLETED


class QueryTelemetryTrace(BaseModel):
    """Full telemetry trace recording step latencies, token counts, and cost."""

    query_id: str
    trace_id: str
    latency_ms: dict[str, float] = Field(default_factory=dict)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    metadata: dict[str, Any] = Field(default_factory=dict)
