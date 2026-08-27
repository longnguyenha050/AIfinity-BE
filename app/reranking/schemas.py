from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.fusion.rrf import FusedCandidate

RerankMode = Literal["off", "text", "vlm", "hybrid"]


class RerankedCandidate(BaseModel):
    """Candidate after multi-mode reranking with granular scores."""

    fused_candidate: FusedCandidate
    rrf_normalized_score: float = 0.0
    text_llm_score: float | None = None
    text_rerank_score: float | None = None
    vlm_score: float | None = None
    final_score: float
    rerank_mode: RerankMode = "text"
    evidence: list[str] = Field(default_factory=list)

    # Legacy compatibility alias
    @property
    def llm_score(self) -> float | None:
        if self.rerank_mode == "vlm":
            return self.vlm_score
        return self.text_llm_score
