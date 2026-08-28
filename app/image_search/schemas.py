from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from app.domain.query import Language
from app.domain.result import KISCandidate
from app.telemetry.token_usage import TokenUsageSummary


class InputImageMetadata(BaseModel):
    sha256: str
    mime_type: str
    width: int
    height: int
    byte_size: int


class ImageSearchOptions(BaseModel):
    language: Language = "vi"
    visual_top_k: int = Field(default=100, ge=1, le=500)
    result_top_k: int = Field(default=50, ge=1, le=100)

    @model_validator(mode="after")
    def validate_top_k_bounds(self) -> ImageSearchOptions:
        self.visual_top_k = max(self.visual_top_k, self.result_top_k)
        return self

class ImageSearchResult(BaseModel):
    query_id: str
    search_type: Literal["image"] = "image"
    results: list[KISCandidate] = Field(default_factory=list)
    engine_traces: list[dict[str, Any]] = Field(default_factory=list)
    input_image: InputImageMetadata
    duration_ms: float = 0.0
    token_usage: TokenUsageSummary | None = None
