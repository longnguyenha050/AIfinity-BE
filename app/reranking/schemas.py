from pydantic import BaseModel, Field

from app.fusion.rrf import FusedCandidate


class RerankedCandidate(BaseModel):
    """Candidate after text-only LLM reranking with combined final score."""

    fused_candidate: FusedCandidate
    llm_score: float | None = None
    rrf_normalized_score: float | None = None
    final_score: float
    evidence: list[str] = Field(default_factory=list)
