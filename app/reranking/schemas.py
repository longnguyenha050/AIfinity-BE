from pydantic import BaseModel, Field

from app.fusion.rrf import FusedCandidate


class VLMRelevanceScore(BaseModel):
    """Detailed visual relevance score from VLM analysis."""

    candidate_id: str
    subject_match: float = 1.0
    action_match: float = 1.0
    object_match: float = 1.0
    attribute_match: float = 1.0
    spatial_match: float = 1.0
    context_match: float = 1.0
    overall_score: float = 1.0
    evidence: list[str] = Field(default_factory=list)


class RerankedCandidate(BaseModel):
    """Candidate after VLM reranking with combined final score."""

    fused_candidate: FusedCandidate
    vlm_score: float
    final_score: float
    evidence: list[str] = Field(default_factory=list)
