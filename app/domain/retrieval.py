from typing import Any

from pydantic import BaseModel, Field


class SearchInput(BaseModel):
    retrieval_query: str
    visual_queries: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    metadata_filter: dict[str, Any] = Field(default_factory=dict)
