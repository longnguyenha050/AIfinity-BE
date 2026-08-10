from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.domain.enums import QueryState
from app.domain.query import EnhancedQuery, ParsedQuery


class QueryStateRecord(BaseModel):
    query_id: str
    raw_query: str
    mode: Literal["auto", "review"] = "auto"
    state: QueryState = QueryState.CREATED

    parsed_query: ParsedQuery | None = None
    enhanced_query: EnhancedQuery | None = None

    version: int = 1
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    audit_log: list[dict[str, Any]] = Field(default_factory=list)
